"""Multigrain experiment plan."""

from __future__ import annotations

import csv
import random

from multigrain.infra.config import config_path, integer
from multigrain.infra.files import digest, file_hash, read_json, write_json
from multigrain.version import VERSION


TARGET_SPLITS = ("train", "val", "test")


def load_evaluation_labels(c, raw):
    data_dir = config_path(c, "DATA_DIR")
    classes_file = config_path(c, "AGENT_CLASSES_FILE", str(data_dir / "classes.json"))
    target_file = config_path(c, "AGENT_TARGETS_FILE", str(data_dir / "targets.tsv"))
    classes = read_json(classes_file)
    classes = sorted(classes, key=lambda x: x["class_id"])
    ids = [r["class_id"] for r in classes]
    if not ids or len(ids) != len(set(ids)) or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError("Invalid classes")
    rows = []
    seen = set()
    lookup = raw["paper_id_to_fine"]
    with target_file.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if (
                r["paper_id"] in seen
                or r["paper_id"] not in lookup
                or r["class_id"] not in ids
                or r["split"] not in TARGET_SPLITS
            ):
                raise ValueError("Invalid/duplicate label row")
            seen.add(r["paper_id"])
            rows.append(
                {
                    "fine_id": lookup[r["paper_id"]],
                    "paper_id": r["paper_id"],
                    "truth": r["class_id"],
                    "split": r["split"],
                }
            )
    return (
        classes,
        rows,
        {"file_sha256": file_hash(target_file), "classes_sha256": file_hash(classes_file)},
    )


def select_plan_targets(plan, rows, dataset, graph_hash, sources):
    if (
        not isinstance(plan, dict)
        or plan.get("schema_version") != 1
        or plan.get("dataset") != dataset
        or plan.get("source_graph_sha256") != graph_hash
        or plan.get("label_source") != sources
    ):
        raise ValueError("Target plan belongs to another graph or label/split version")
    paper_ids = plan.get("paper_ids")
    split = plan.get("split")
    if (
        split not in TARGET_SPLITS
        or not isinstance(paper_ids, list)
        or not paper_ids
        or any(not isinstance(paper_id, str) for paper_id in paper_ids)
        or len(paper_ids) != len(set(paper_ids))
        or plan.get("size") != len(paper_ids)
    ):
        raise ValueError("Invalid target plan split or node list")
    eligible = {row["paper_id"]: row for row in rows if row["split"] == split}
    if not set(paper_ids) <= eligible.keys():
        raise ValueError("Target plan includes a node outside its declared split")
    return [eligible[paper_id] for paper_id in paper_ids]


def freeze_inputs(c, data, folder, store):
    existing = folder / "evaluation_inputs.json"
    plan = read_json(config_path(c, "AGENT_TARGET_PLAN")) if c.get("AGENT_TARGET_PLAN") else None
    if existing.exists() and store.meta("evaluation_input_sha256"):
        fixed = read_json(existing)
        if digest(fixed) != store.meta("evaluation_input_sha256"):
            raise ValueError("Evaluation input changed")
        if plan is not None and fixed["selection"].get("target_plan_sha256") != digest(plan):
            raise ValueError("Target plan changed; choose a new experiment ID")
        return fixed
    if c["DATASET"] != data["coarse"]["dataset"]:
        raise ValueError("Dataset mismatch")
    raw = data["raw"]
    classes, rows, sources = load_evaluation_labels(c, raw)
    split = c.get("AGENT_TARGET_SPLIT", "val")
    if plan is not None:
        targets = select_plan_targets(plan, rows, c["DATASET"], raw["graph_sha256"], sources)
        selection = {
            "target_split": plan["split"],
            "target_limit": len(targets),
            "target_seed": plan.get("seed"),
            "target_plan_sha256": digest(plan),
            "sampling": plan.get("sampling"),
        }
    else:
        if split not in TARGET_SPLITS:
            raise ValueError("Target split must be train, val or test")
        targets = sorted([r for r in rows if r["split"] == split], key=lambda x: x["fine_id"])
        seed = integer(c, "AGENT_TARGET_SEED", 234)
        random.Random(seed).shuffle(targets)
        if c.get("AGENT_TARGET_LIMIT"):
            targets = targets[: integer(c, "AGENT_TARGET_LIMIT", minimum=1)]
        selection = {
            "target_split": split,
            "target_limit": c.get("AGENT_TARGET_LIMIT", ""),
            "target_seed": seed,
        }
    if not targets:
        raise ValueError("No targets selected")
    fixed = {
        "schema_version": VERSION,
        "source_graph_sha256": raw["graph_sha256"],
        "classes": classes,
        "targets": targets,
        "split_source": sources if plan is not None else {"file_sha256": sources["file_sha256"]},
        "selection": selection,
    }
    if existing.exists() and read_json(existing) != fixed:
        raise ValueError("Unregistered evaluation snapshot conflict")
    if plan is not None:
        store.pin("target_plan_sha256", digest(plan))
    write_json(existing, fixed)
    store.pin("evaluation_input_sha256", digest(fixed))
    return fixed
