"""Multigrain experiment runner."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
from dataclasses import asdict
from pathlib import Path
import json
import re
import sqlite3
import subprocess
import time
import uuid

from multigrain.agent.context import (
    TokenCounter,
    agent_payload,
    context_input_limit,
    make_sample_state,
    prediction_only,
)
from multigrain.agent.loop import run_sample_turns
from multigrain.agent.prompts import (
    MODES,
    PREDICTION_RETRY_PROMPT,
    RETRY_PROMPT,
    SEARCH_RETRY_PROMPT,
    system_prompt,
)
from multigrain.agent.protocol import (
    AGENT_THINKING,
    AGENT_TOOL_CHOICE,
    NORMALIZATION_VERSION,
    arguments,
    assistant_message,
    prepare_search,
    tool_response,
    tool_schemas,
    validate_prediction,
)
from multigrain.experiment.plan import freeze_inputs
from multigrain.graph.artifacts import load_search_data
from multigrain.infra.concurrency import bounded_jobs, process_lock, worker_count
from multigrain.infra.config import (
    boolean,
    config_path,
    csv_values,
    integer,
    public_config,
    record_launch,
    stage_fingerprint,
)
from multigrain.infra.errors import ConfigFailure
from multigrain.infra.files import digest, ordered_json, read_json, redact, write_json
from multigrain.infra.llm import api_runtime, request_model
from multigrain.infra.storage import Store
from multigrain.infra.timing import (
    NANOSECONDS, SCHEMA_VERSION, Interval, activate, phase, run_session, sample_session,
)
from multigrain.retrieval.cache import PPRCache
from multigrain.retrieval.ranking import Retrieval
from multigrain.retrieval.settings import RetrievalSettings
from multigrain.version import AGENT_ALGORITHM, QUERY_PROTOCOL_VERSION, VERSION


def verify_tool_capability(store, c, classes, schemas, counter):
    from multigrain.infra.llm import verify_deployment

    identity = verify_deployment(store, c, "AGENT")
    namespaces = c["_cache_namespaces"]
    capability_hash = digest([
        identity, counter.identity, store.meta("prompt_schema"), AGENT_TOOL_CHOICE, AGENT_THINKING,
        c["_probe_namespace"],
    ])
    if store.meta("capability_verified") == capability_hash:
        return
    class_id = classes[0]["class_id"]
    k = integer(c, "AGENT_MIN_K", 1, 1)
    size = min(2, integer(c, "AGENT_MAX_SEARCH_CALLS_PER_ROUND", 4, 1))
    reasons = {"normal": 0, "missing": 0, "type": 0, "empty": 0, "long": 0}
    normalizations = {}
    for mode in namespaces:
        tools = schemas[mode]
        owner = f"capability:agent:{capability_hash[:16]}:{mode}"
        centers = {
            "fine_only": ("F:0",), "coarse_only": ("C:0", "C:1"), "multi": ("C:0", "F:1"),
        }[mode][:size]
        requested = [("search_neighbors", {"search": [[node, k] for node in centers],
                                           "reason": "Validate the tool interface."})]
        if mode == "multi":
            requested.append(("expand_community", {
                "search": [[f"C:{n}", k] for n in range(size)],
                "reason": "Validate the member search interface.",
            }))
        stages = [
            requested,
            [("predict", {"prediction": class_id, "reason": "Validate the prediction interface."})],
        ]
        messages = [{"role": "system", "content": "Validate native tool calls. Follow each user instruction."}]
        for step, expected in enumerate(stages, 1):
            disclosed = prediction_only(tools) if step == 2 else tools
            instruction = "\n".join(
                f"Call {name} once with these arguments: {ordered_json(args)}"
                for name, args in expected
            )
            messages = messages + [{"role": "user", "content": instruction}]
            payload = agent_payload(c, messages, disclosed, probe=True,
                                    namespace=f"{c['_probe_namespace']}_{mode}")
            try:
                if counter(messages, disclosed, payload=payload) > context_input_limit(c):
                    raise ConfigFailure("Capability request exceeds context capacity.")
                raw, aid = request_model(store, c, "AGENT", owner, step, 0, payload)
            except ConfigFailure as error:
                raise ConfigFailure(f"{mode} tool_choice=required capability check failed: {error}") from error
            try:
                message, calls = tool_response(raw, messages)
                if [call["name"] for call in calls] != [name for name, _ in expected]:
                    raise ValueError("Unexpected native tool call count or order.")
                for call, (name, expected_args) in zip(calls, expected, strict=True):
                    args = arguments(call)
                    if name == "predict":
                        validate_prediction(args, classes)
                    else:
                        prepare_search(call)
                        pairs = call["normalized_arguments"]["search"]
                        if pairs != expected_args["search"] or any(type(pair[1]) is not int for pair in pairs):
                            raise ValueError("Unexpected search pairs.")
                        # The capability check must demonstrate native pair generation, not just compatibility.
                        if not call["standard_protocol"]:
                            raise ValueError("The deployment did not generate the standard search pair protocol.")
                    reasons[call["reason_issue"] or "normal"] += 1
                    for tag in call.get("normalization_types", []):
                        normalizations[tag] = normalizations.get(tag, 0) + 1
                actual = (raw.get("usage") or {}).get("prompt_tokens")
                margin = integer(c, "AGENT_CONTEXT_SAFETY_TOKENS", 256)
                if actual is None and counter.exact:
                    raise ValueError("The tokenizer check requires reported input usage.")
                if actual is not None:
                    estimate = counter(messages, disclosed, payload=payload)
                    if (abs(actual - estimate) if counter.exact else actual - estimate) > margin:
                        raise ValueError("Tokenizer or prompt token count mismatch.")
                messages = messages + [assistant_message(message, calls)] + [
                    {"role": "tool", "tool_call_id": call["id"],
                     "content": "Prediction accepted." if call["name"] == "predict" else "Tool call verified."}
                    for call in calls
                ]
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
                failure = {"owner": owner, "step_id": step, "attempt_id": aid,
                           "code": "TOOL_PROBE_FAILED", "exposed": False}
                with store.tx() as db:
                    db.execute("UPDATE requests SET rejected=1 WHERE id=?", (aid,))
                store.failure(**failure)
                raise ConfigFailure(f"{mode} tool_choice=required capability check failed at round {step}: {error}") from error
    store.set_meta("remote_tool_capabilities", {
        "modes": list(namespaces), "tool_choice": AGENT_TOOL_CHOICE, "predict_only_verified": True,
        "search_schema_variant": c.get("AGENT_SEARCH_SCHEMA_VARIANT", "prefix_items"),
        "normalization_types": normalizations,
        "native_pairs_verified": True, "multi_native_calls_verified": "multi" in namespaces,
        "batched_queries_verified": size > 1, "queries_per_call_verified": size,
        "reasons": reasons, "token_count": "local_tokenizer" if counter.exact else "utf8_envelope_estimate",
    })
    store.set_meta("capability_verified", capability_hash)


def run_tasks(store, plan, data, c, classes, schemas, counter, *, session=None):
    workers = worker_count(c, "AGENT")
    retry_limit = integer(c, "MAX_RECOVERY_CYCLES_PER_LAUNCH", 3, 1)
    eligible = {"pending", "running", "retry_pending", "config_failure"}
    statuses = store.task_statuses()
    queue = {key: 0.0 for key in plan if statuses[key] in eligible}
    cycles = {}
    retrieval_settings = RetrievalSettings.from_config(c)
    ppr_cache = PPRCache(data) if retrieval_settings.mode == "semantic_ppr" else None
    for key in queue:
        if statuses[key] == "retry_pending":
            queue[key] = store.task(key).get("next_retry_at", 0)

    def work(item):
        key, enqueued = item
        interval = Interval() if session else None
        with activate(interval), phase("storage_seconds"):
            connection = Store(store.path, initialize=False)
        with closing(connection.db):
            sample = sample_session(
                connection, key, interval=interval, session=session, queue_ns=enqueued,
            ) if session else nullcontext({})
            with sample as timing:
                mode = connection.task(key)["mode"]
                retrieval = Retrieval(data, retrieval_settings, ppr_cache)
                result = run_sample_turns(
                    connection, key, data, c, classes, schemas[mode], counter, retrieval=retrieval,
                )
                timing["status"] = result[0]
            return key, *result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        while queue:
            now = time.time()
            ready = [key for key, timestamp in queue.items() if timestamp <= now]
            if not ready:
                time.sleep(max(0, min(5, min(queue.values()) - now)))
                continue
            enqueued = time.perf_counter_ns()
            for key in ready:
                del queue[key]
            stop_dispatch = False

            def pending():
                for key in ready:
                    if stop_dispatch:
                        break
                    yield key, enqueued

            for key, status, retry_at in bounded_jobs(executor, pending(), work, workers):
                print("TASK", key, status, flush=True)
                if status == "retry_pending":
                    cycles[key] = cycles.get(key, 0) + 1
                    if cycles[key] < retry_limit:
                        queue[key] = retry_at
                if status in ("config_failure", "data_failure"):
                    stop_dispatch = True
            if stop_dispatch:
                break


def cache_isolation(c):
    """Verify isolation or record the explicit opt-in to a shared-cache experiment."""
    if c.get("AGENT_MODEL_MODE") != "api" or not c.get("_remote_identity"):
        raise ConfigFailure("No verified cache isolation backend for this Stage 2 deployment.")
    allow_shared = boolean(c, "AGENT_ALLOW_SHARED_CACHE", False)

    def shared(report=None):
        if not allow_shared:
            raise ConfigFailure("The cache isolation report does not verify this deployment.")
        status = {
            "mechanism": "shared_cache",
            "requested_namespace_field": "user_id",
            "strict_isolation_verified": False,
            "exploratory": True,
            "cross_mode_cache_and_latency_may_be_affected": True,
        }
        if isinstance(report, dict) and report.get("deployment_sha256") == c["_remote_identity"]:
            status["unverified_report_sha256"] = digest(report)
            status["report_status"] = "failed" if report.get("status") == "failed" else "unverified"
        return status

    if not c.get("AGENT_CACHE_ISOLATION_REPORT"):
        if allow_shared:
            return shared()
        raise ConfigFailure("Verified cache isolation is required. Set AGENT_CACHE_ISOLATION_REPORT.")
    path = config_path(c, "AGENT_CACHE_ISOLATION_REPORT").resolve()
    if any(part.lower() == "private" for part in path.parts) or path.suffix.lower() != ".json":
        raise ConfigFailure("Choose a public JSON cache isolation report.")
    try:
        report = read_json(path)
    except (OSError, ValueError) as error:
        if allow_shared:
            return shared()
        raise ConfigFailure("The public cache isolation report could not be read.") from error
    groups = report.get("groups", []) if isinstance(report, dict) else []
    valid = (
        isinstance(report, dict) and report.get("mechanism") == "deepseek_user_id"
        and report.get("deployment_sha256") == c["_remote_identity"]
        and report.get("status") != "failed" and report.get("valid_for_formal_run") is not False
        and isinstance(report.get("provider_evidence"), str) and bool(report["provider_evidence"].strip())
        and isinstance(groups, list) and len(groups) >= 2
    )
    namespaces = set()
    for group in groups if isinstance(groups, list) else []:
        # Each entry represents two fresh namespaces tested with the same long prefix.
        if not isinstance(group, dict):
            valid = False
            break
        pair = [group.get("a_namespace"), group.get("b_namespace")]
        counts = [group.get(f"{attempt}_{kind}") for attempt in ("a_first", "a_repeat", "b_first", "b_repeat")
                  for kind in ("hit", "miss")]
        if (
            not all(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) for value in pair)
            or len(set(pair)) != 2 or namespaces.intersection(pair)
            or not all(type(count) is int and count >= 0 for count in counts)
            or group["a_first_hit"] != 0 or group["b_first_hit"] != 0
            or min(group["a_first_miss"], group["b_first_miss"],
                   group["a_repeat_hit"], group["b_repeat_hit"]) <= 0
        ):
            valid = False
            break
        namespaces.update(pair)
    if not valid:
        return shared(report)
    return {"mechanism": "deepseek_user_id", "verification_sha256": digest(report)}


def source_revision():
    root = str(Path(__file__).resolve().parents[2])
    try:
        revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True, timeout=3).strip()
        status = subprocess.check_output(
            ["git", "-C", root, "status", "--porcelain"], text=True, timeout=3,
        )
        return {"commit": revision, "dirty": bool(status.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def agent_modes(c):
    modes = csv_values(c, "AGENT_MODES", "fine_only,coarse_only,multi")
    if not modes or not set(modes) <= MODES:
        raise ConfigFailure("Invalid Stage 2 modes. Choose fine_only, coarse_only, or multi.")
    return modes


def run(c, *, capability_only=False):
    run_interval = Interval()
    retrieval = RetrievalSettings.from_config(c)
    c = {**c, **retrieval.env(), "AGENT_ENABLE_THINKING": "false"}
    modes = agent_modes(c)
    repeats = [int(x) for x in csv_values(c, "AGENT_REPEAT_IDS", "0")]
    if not repeats:
        raise ConfigFailure("At least one repeat is required.")
    isolation = cache_isolation(c)
    if isolation["mechanism"] == "shared_cache":
        print(
            "WARNING: exploratory shared-cache run. Cross-mode cache reuse may affect token costs and latency.",
            flush=True,
        )
    folder = config_path(c, "EXPERIMENT_ROOT") / c["EXPERIMENT_ID"]
    fingerprint = stage_fingerprint(c, "agent")
    db_path = folder / "experiment.sqlite"
    if db_path.is_file():
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            existing = db.execute("SELECT value FROM meta WHERE key='config'").fetchone()
            if existing is not None and json.loads(existing[0]) != fingerprint:
                raise ConfigFailure("Experiment identity changed. Choose a new experiment ID.")
    with process_lock(folder), ExitStack() as cleanup:
        store = Store(folder / "experiment.sqlite")
        cleanup.callback(store.db.close)
        store.pin("config", fingerprint)
        store.pin("agent_protocol", AGENT_ALGORITHM)
        store.pin("cache_isolation", isolation)
        store.pin("timing_schema_version", SCHEMA_VERSION)
        store.enable_timing()
        cleanup.callback(store.export_timing, folder / "exports")
        session = cleanup.enter_context(run_session(
            store, interval=run_interval, modes=modes, workers=worker_count(c, "AGENT"),
            capability_only=capability_only,
        ))
        namespace = store.meta("run_namespace") or uuid.uuid4().hex
        store.pin("run_namespace", namespace)
        c["_cache_namespaces"] = {mode: f"v40_{namespace}_{mode}" for mode in modes}
        c["_probe_namespace"] = f"v40_{namespace}_probe"
        record_launch(folder, c, "agent")
        store.recover_sent()
        data = load_search_data(config_path(c, "AGENT_GRAPH_BUILD_DIR"))
        store.pin("graph_manifest", data["manifest_hash"])
        fixed = freeze_inputs(c, data, folder, store)
        classes = fixed["classes"]
        schemas = {mode: tool_schemas(classes, c, mode=mode) for mode in sorted(MODES)}
        prompts = {mode: system_prompt(classes, mode) for mode in sorted(MODES)}
        schema_hash = digest({mode: ordered_json(tools) for mode, tools in schemas.items()})
        store.pin("prompt_schema", digest({
            "system": prompts, "ordered_schema": schema_hash,
            "retry_prompts": [RETRY_PROMPT, SEARCH_RETRY_PROMPT, PREDICTION_RETRY_PROMPT],
            "normalization": NORMALIZATION_VERSION, "query_protocol": QUERY_PROTOCOL_VERSION,
            "schema_variant": c.get("AGENT_SEARCH_SCHEMA_VARIANT", "prefix_items"),
            "rendering_and_execution": AGENT_ALGORITHM, "cache_mechanism": isolation["mechanism"],
            "tool_choice": AGENT_TOOL_CHOICE, "thinking": AGENT_THINKING,
        }))
        source = store.meta("source_revision")
        if source is None:
            source = source_revision()
            store.pin("source_revision", source)
        counter = TokenCounter(c)
        store.pin("tokenizer_template", counter.identity)
        plan = []
        known_tasks = store.task_statuses()
        for rp, repeat in enumerate(repeats):
            for tp, target in enumerate(fixed["targets"]):
                offset = (rp + tp) % len(modes)
                order = modes[offset:] + modes[:offset]
                for mode in order:
                    key = f"{repeat}:{mode}:{target['fine_id']}"
                    plan.append(key)
                    if key not in known_tasks:
                        state = make_sample_state(
                            data, target["fine_id"], mode, classes, c, counter, repeat=repeat, schemas=schemas[mode],
                        )
                        store.save_task(
                            key,
                            {
                                "repeat_id": repeat,
                                "mode": mode,
                                "target_id": target["fine_id"],
                                "paper_id": target["paper_id"],
                                "status": "pending",
                                "prediction": None,
                                "failure_code": None,
                                "state": state,
                                "active": None,
                            },
                        )
        store.pin("plan", plan)
        store.pin("repeat_ids", repeats)
        store.pin("modes", modes)
        write_json(
            folder / "manifest.json",
            {
                "schema_version": VERSION,
                "experiment_id": c["EXPERIMENT_ID"],
                "algorithm": AGENT_ALGORITHM,
                "thinking_request": AGENT_THINKING,
                "search_schema_variant": c.get("AGENT_SEARCH_SCHEMA_VARIANT", "prefix_items"),
                "retrieval": asdict(retrieval),
                "normalization_version": NORMALIZATION_VERSION,
                "query_protocol_version": QUERY_PROTOCOL_VERSION,
                "timing_schema_version": SCHEMA_VERSION,
                "ppr_cache_scope": "one run dispatch; shared across modes; cold at each start",
                "python_version": __import__("platform").python_version(),
                "renderer_version": "v4.0",
                "dynamic_disclosure_version": "v4.0",
                "tool_choice": AGENT_TOOL_CHOICE,
                "git_commit_sha": source["commit"],
                "git_dirty": source["dirty"],
                "last_launch_source": source_revision(),
                "tool_schema_sha256": schema_hash,
                "cache_isolation": isolation,
                "run_namespace": namespace,
                "mode_namespaces": c["_cache_namespaces"],
                "probe_namespace_prefix": c["_probe_namespace"],
                "system_prompt_sha256_by_mode": {m: digest(text) for m, text in prompts.items()},
                "config_hash": store.meta("config"),
                "graph_manifest_sha256": data["manifest_hash"],
                "evaluation_input_sha256": digest(fixed),
            },
        )
        write_json(
            folder / "run_config.json",
            dict(
                public_config(c),
                planned_targets=[x["fine_id"] for x in fixed["targets"]],
                modes=modes,
                repeat_ids=repeats,
                plan=plan,
                cache_isolation=isolation,
                effective_config=redact(c.get("_public_snapshot")),
                run_namespace=namespace,
                mode_namespaces=c["_cache_namespaces"],
                probe_namespace_prefix=c["_probe_namespace"],
            ),
        )
        with api_runtime(c, "AGENT") as runtime:
            verify_tool_capability(store, runtime, classes, schemas, counter)
            manifest = read_json(folder / "manifest.json")
            manifest["deployment"] = store.meta("AGENT_deployment")
            manifest["prompt_schema_sha256"] = store.meta("prompt_schema")
            write_json(folder / "manifest.json", manifest)
            session["initialization_seconds"] = (run_interval.clock() - run_interval.started_ns) / NANOSECONDS
            if capability_only:
                store.export(folder / "exports")
                print("CAPABILITY_FINISHED", folder, flush=True)
                return 0
            dispatch_started = time.monotonic()
            try:
                run_tasks(store, plan, data, runtime, classes, schemas, counter, session=session["session_id"])
            finally:
                elapsed = store.meta("inference_wall_seconds", 0) + time.monotonic() - dispatch_started
                store.set_meta("inference_wall_seconds", elapsed)
                manifest["inference_wall_seconds"] = elapsed
                write_json(folder / "manifest.json", manifest)
        store.export(folder / "exports")
        incomplete = sum(
            status not in ("submitted", "protocol_failure", "context_failure")
            for status in store.task_statuses().values()
        )
        print("INFERENCE_FINISHED", folder, "incomplete=", incomplete, flush=True)
        session["status"] = "partial" if incomplete else "finished"
        return 2 if incomplete else 0


def main():
    from multigrain.cli import legacy_main

    legacy_main('infer')
