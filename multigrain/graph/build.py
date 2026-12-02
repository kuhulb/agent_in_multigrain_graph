"""Multigrain graph build."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import subprocess
import time

from multigrain.graph.coarsening import make_coarse
from multigrain.graph.dataset import load_raw_graph
from multigrain.graph.embeddings import encode_artifacts
from multigrain.graph.summarization import prepare_summary
from multigrain.infra.concurrency import StageBusy, bounded_jobs, process_lock, worker_count
from multigrain.infra.config import (
    boolean,
    config_path,
    integer,
    public_config,
    record_launch,
    stage_fingerprint,
)
from multigrain.infra.errors import ConfigFailure, RetryLater
from multigrain.infra.files import digest, file_hash, read_json, redact, write_json
from multigrain.infra.llm import api_runtime
from multigrain.infra.storage import Store
from multigrain.infra.usage import usage_for
from multigrain.version import VERSION


def build(c):
    if integer(c, "GRAPH_COARSEN_LEVELS", 1, 1) != 1:
        raise ValueError("Only one coarsening level is supported")
    if not boolean(c, "EMBED_L2_NORMALIZE", True):
        raise ValueError("This experiment requires L2 normalization")
    folder = config_path(c, "GRAPH_OUTPUT_ROOT") / c["GRAPH_BUILD_ID"]
    with process_lock(folder):
        manifest_path = folder / "build_manifest.json"
        existing = read_json(manifest_path) if manifest_path.is_file() else {}
        fingerprint = stage_fingerprint(c, "build")
        if existing.get("status") == "ready" and existing.get("graph_config_hash") != fingerprint:
            raise ConfigFailure("Ready graph fingerprint differs; choose a new build ID")
        raw = load_raw_graph(config_path(c, "DATA_DIR"))
        if existing.get("status") == "ready":
            if existing.get("source_graph_sha256") != raw["graph_sha256"]:
                raise ConfigFailure("Ready graph source differs; choose a new build ID")
            for artifact in existing["artifacts"]:
                path = (folder / artifact["path"]).resolve()
                if not path.is_relative_to(folder.resolve()) or file_hash(path) != artifact["sha256"]:
                    raise ValueError("Ready artifact checksum mismatch")
            print("ALREADY_READY", folder)
            return folder
        store = Store(folder / "build.sqlite")
        store.pin("config", fingerprint)
        record_launch(folder, c, "build")
        store.recover_sent()
        store.pin("graph_sha256", raw["graph_sha256"])
        store.pin("louvain_binary", file_hash(config_path(c, "GRAPH_LOUVAIN_BYTECODE")))
        snapshot = public_config(c)
        if c.get("_public_snapshot") is not None:
            snapshot["effective_config"] = redact(c["_public_snapshot"])
        write_json(folder / "build_config.json", snapshot)
        write_json(folder / "artifacts/raw_graph.json", raw)
        manifest = {
            "status": "building",
            "schema_version": VERSION,
            "graph_build_id": c["GRAPH_BUILD_ID"],
        }
        write_json(folder / "build_manifest.json", manifest)
        partition_path = folder / "artifacts/partition.json"
        if not partition_path.exists():
            worker_input = folder / "artifacts/louvain_input.json"
            write_json(
                worker_input,
                {
                    "seed": integer(c, "GRAPH_SEED", 234),
                    "num_nodes": len(raw["papers"]),
                    "fine_edges": raw["fine_edges"],
                },
            )
            args = [
                str(config_path(c, "LOUVAIN_PYTHON")),
                str(Path(__file__).resolve().parents[2] / "scripts/louvain_worker.py"),
                "--input",
                str(worker_input),
                "--output",
                str(partition_path),
                "--bytecode",
                str(config_path(c, "GRAPH_LOUVAIN_BYTECODE")),
            ]
            log = folder / "debug/louvain.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as stream:
                subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=True)
        partition = read_json(partition_path)
        if partition["source_sha256"] != store.meta("louvain_binary"):
            raise ValueError("Cached partition bytecode identity changed")
        store.pin("louvain_sha256", partition["source_sha256"])
        coarse = make_coarse(raw, partition, c["DATASET"])
        from multigrain.infra.llm import verify_deployment

        with api_runtime(dict(c, _mapping=coarse["node_to_coarse"]), "GRAPH") as runtime:
            verify_deployment(store, runtime, "GRAPH")
            workers = worker_count(c, "GRAPH")
            if workers == 1:
                for i, row in enumerate(coarse["communities"]):
                    coarse["communities"][i] = prepare_summary(raw, row, runtime, store)
                    print("SUMMARY", i + 1, "/", len(coarse["communities"]), flush=True)
            else:
                pending = []
                for row in coarse["communities"]:
                    i = row["id"]
                    cached = store.artifact(f"summary:{i}")
                    if cached is None:
                        pending.append(row)
                    else:
                        coarse["communities"][i] = cached

                def work(row):
                    connection = Store(store.path, initialize=False)
                    with closing(connection.db):
                        return prepare_summary(raw, row, runtime, connection)

                finished = len(coarse["communities"]) - len(pending)
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    for summary in bounded_jobs(executor, pending, work, workers):
                        coarse["communities"][summary["id"]] = summary
                        finished += 1
                        print("SUMMARY", finished, "/", len(coarse["communities"]), flush=True)
        coarse["build_config"] = {
            "algorithm": "multigrain-v3.1",
            "level_source": "original Python 3.10 bytecode",
            "input_weight": 1,
            "q_norm": "logical-edge minmax",
            "level_q_norm": "original zscore",
        }
        usage = usage_for(store.db)
        coarse["build_usage"] = {
            **usage,
            "request_attempts": usage["attempts"],
            "known_input_tokens": usage["input_tokens"],
            "known_output_tokens": usage["output_tokens"],
            "summary_fallbacks": sum(x["summary_source"] != "llm" for x in coarse["communities"]),
        }
        write_json(folder / "artifacts/coarse_graph.json", coarse)
        import numpy as np

        degrees = Counter()
        for edge in coarse["coarse_edges"]:
            degrees[edge["u"]] += 1
            degrees[edge["v"]] += 1
        statistics = {}
        for name, values in {
            "fine_degree": [len(x) for x in raw["fine_adj"]],
            "coarse_degree": [degrees[i] for i in range(len(coarse["communities"]))],
            "community_size": [x["size"] for x in coarse["communities"]],
        }.items():
            statistics[name] = {
                "quantiles": dict(
                    zip(
                        ["min", "p25", "p50", "p75", "p90", "p95", "p99", "max"],
                        np.quantile(values, [0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1]).tolist(),
                    )
                ),
                "mean": float(np.mean(values)),
                "zero_fraction": sum(x == 0 for x in values) / len(values),
            }
        write_json(folder / "graph_statistics.json", statistics)
        # Release only our local model's prefix KV cache before BGE needs GPU memory.
        deployment = store.meta("GRAPH_deployment", {})
        if (
            deployment.get("engine") == "transformers-p100"
            and c["GRAPH_LLM_BASE_URL"] == "http://127.0.0.1:18082/v1"
        ):
            import httpx

            httpx.post(
                "http://127.0.0.1:18082/admin/clear_cache", json={}, timeout=30
            ).raise_for_status()
        meta = encode_artifacts(raw, coarse, c, folder, store)
        files = [
            "artifacts/raw_graph.json",
            "artifacts/partition.json",
            "artifacts/coarse_graph.json",
            "embeddings/embedding_meta.json",
            "graph_statistics.json",
        ] + [x["path"] for x in meta["files"]]
        manifest.update(
            status="ready",
            source_graph_sha256=raw["graph_sha256"],
            dataset=c["DATASET"],
            graph_config_hash=stage_fingerprint(c, "build"),
            embedding_config_hash=digest({k: v for k, v in c.items() if k.startswith("EMBED_")}),
            model_settings={
                "summary": store.meta("GRAPH_deployment"),
                "thinking_enabled": boolean(c, "GRAPH_ENABLE_THINKING"),
                "embedding_revision": c["EMBED_MODEL_REVISION"],
            },
            artifacts=[{"path": p, "sha256": file_hash(folder / p)} for p in files],
        )
        store.export(folder / "debug/exports")
        write_json(folder / "build_manifest.json", manifest)
        print("BUILD_READY", folder, flush=True)
        return folder


def build_with_recovery(c, build_fn):
    cycles = integer(c, "MAX_RECOVERY_CYCLES_PER_LAUNCH", 3, 1)
    for cycle in range(cycles):
        try:
            return build_fn(c)
        except RetryLater as e:
            print("BUILD_RETRY_PENDING", e, flush=True)
            if cycle + 1 < cycles:
                time.sleep(integer(c, "RETRY_COOLDOWN_SECONDS", 60))
        except StageBusy:
            raise
        except Exception as e:
            import traceback

            folder = config_path(c, "GRAPH_OUTPUT_ROOT") / c["GRAPH_BUILD_ID"]
            with process_lock(folder):
                manifest_path = folder / "build_manifest.json"
                if manifest_path.is_file() and read_json(manifest_path).get("status") == "ready":
                    raise
                store = Store(folder / "build.sqlite")
                store.failure(
                    owner="build",
                    code=type(e).__name__,
                    message=str(e),
                    traceback=traceback.format_exc(),
                    exposed=False,
                )
                store.export(folder / "debug/exports")
            raise
    raise RetryLater("Build recovery allowance exhausted")
