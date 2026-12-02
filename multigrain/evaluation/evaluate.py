"""Multigrain evaluation evaluate."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path
import argparse
import csv
import io
import json
import sqlite3

from multigrain.evaluation.metrics import metrics, token_summary
from multigrain.infra.config import config_path, csv_values, load_env
from multigrain.infra.files import atomic_bytes, digest, read_json, write_json, write_jsonl
from multigrain.infra.storage import result_for_task
from multigrain.infra.usage import TOKEN_FIELDS, usage_for


STATUSES = {
    "pending",
    "running",
    "retry_pending",
    "config_failure",
    "data_failure",
    "context_failure",
    "protocol_failure",
    "submitted",
}


METHOD_TERMINAL = {"submitted", "protocol_failure"}


EVAL_VERSION = 7


def evaluate_rows(results, label_data, options):
    targets = options["planned_targets"]
    modes = options["modes"]
    repeats = options["repeat_ids"]
    v40 = options.get("algorithm") in (
        "multigrain-agent-v4.0", "multigrain-agent-v4.1", "multigrain-agent-v4.2", "multigrain-agent-v4.5",
    )
    if any(len(x) != len(set(x)) or not x for x in (targets, modes, repeats)):
        raise ValueError("Nonempty unique plan fields required")
    classes = [x["class_id"] for x in label_data["classes"]]
    if not classes or len(classes) != len(set(classes)):
        raise ValueError("Duplicate/empty classes")
    truth = {}
    for row in label_data["targets"]:
        target = row["fine_id"]
        if type(target) is not int or target < 0 or target in truth:
            raise ValueError("Duplicate or invalid evaluation target ID")
        truth[target] = row["truth"]
    class_set = set(classes)
    planned = set(targets)
    if not planned <= truth.keys() or any(v not in class_set for v in truth.values()):
        raise ValueError("Invalid label plan")
    group_keys = {(r, m) for r in repeats for m in modes}
    indexed = {}
    for row in results:
        key = (row["repeat_id"], row["mode"], row["target_id"])
        if key in indexed:
            raise ValueError("Duplicate task key")
        if row["status"] not in STATUSES:
            raise ValueError("Unknown status")
        if row["status"] == "submitted":
            if row.get("prediction") not in classes:
                raise ValueError("Invalid prediction")
        elif row.get("prediction") is not None:
            raise ValueError("Failed/pending task contains a prediction")
        if key[:2] not in group_keys or key[2] not in planned:
            raise ValueError("Unexpected result outside requested plan")
        indexed[key] = row
    normalized = []
    summary = []
    paired = []
    for repeat in repeats:
        for mode in modes:
            for target in targets:
                row = indexed.get(
                    (repeat, mode, target),
                    {
                        "repeat_id": repeat,
                        "mode": mode,
                        "target_id": target,
                        "status": "missing",
                        "prediction": None,
                    },
                )
                normalized.append(
                    dict(
                        row,
                        truth=truth[target],
                        correct=row["prediction"] == truth[target]
                        if row["status"] == "submitted"
                        else None,
                    )
                )
    lookup = {(r["repeat_id"], r["mode"], r["target_id"]): r for r in normalized}
    for repeat in repeats:
        common = [
            t
            for t in targets
            if all(lookup[repeat, m, t]["status"] in METHOD_TERMINAL for m in modes)
        ]
        for mode in modes:
            rows = [lookup[repeat, mode, t] for t in targets]
            scored = metrics([lookup[repeat, mode, t] for t in common], truth, classes)
            planned_scores = metrics(rows, truth, classes)
            success_scores = metrics([r for r in rows if r["status"] == "submitted"], truth, classes)
            summary.append(
                {
                    "repeat_id": repeat,
                    "mode": mode,
                    "planned_n": len(targets),
                    "submitted": sum(r["status"] == "submitted" for r in rows),
                    "submission_rate": sum(r["status"] == "submitted" for r in rows) / len(targets),
                    "end_to_end_accuracy": sum(
                        r["status"] == "submitted" and r["prediction"] == truth[r["target_id"]]
                        for r in rows
                    )
                    / len(targets),
                    "end_to_end_macro_f1": planned_scores["macro_f1"],
                    "submitted_accuracy": success_scores["accuracy"],
                    "submitted_macro_f1": success_scores["macro_f1"],
                    "failed_n": sum(r["status"] in {
                        "protocol_failure", "context_failure", "config_failure", "data_failure",
                    } for r in rows),
                    "failure_rate": sum(
                        r["status"] in {"protocol_failure", "context_failure", "config_failure", "data_failure"}
                        for r in rows
                    ) / len(targets),
                    "common_n": len(common),
                    "common_accuracy": scored["accuracy"],
                    "common_macro_f1": scored["macro_f1"],
                    **{
                        "status_" + s: sum(r["status"] == s for r in rows)
                        for s in sorted(STATUSES | {"missing"})
                    },
                    **token_summary([r.get("usage", {}) for r in rows]),
                }
            )
            for field in (
                "graph_tool_calls",
                "coarse_center_queries",
                "model_rounds",
                "new_fine_nodes",
                "community_calls",
                "retrieved_chars",
                "initial_evidence_chars",
                "distinct_accessed_coarse_nodes",
                "distinct_accessed_fine_nodes",
                "request_attempts",
            ):
                values = [
                    r.get("counts", {}).get(field)
                    for r in rows
                    if r.get("counts", {}).get(field) is not None
                ]
                summary[-1][field + "_mean"] = sum(values) / len(values) if values else None
            for field in (
                "tool_ok_rounds", "tool_partial_rounds", "tool_failed_rounds", "rounds_with_new_evidence",
                "model_rounds", "api_attempts", "api_retries", "repair_attempts", "logical_queries",
                "tool_calls", "invalid_queries", "empty_queries", "skipped_queries", "sample_recoveries",
                "returned_relations", "seen_relations", "duplicate_queries", "new_fine_nodes",
                "new_coarse_nodes", "retrieved_chars", "granularity_switches", "rolled_back_generations",
                "reason_anomalies", "reason_order_measured", "reason_first",
                "accepted_standard_search_calls", "accepted_compatible_search_calls",
                "requested_subqueries_in_accepted_calls", "pair_structure_errors",
                "semantic_query_errors", "queries_without_new_text",
                "repeated_error_repairs", "repeated_error_predict_only",
                "unrecoverable_argument_errors",
            ):
                values = [r["counts"][field] for r in rows if field in r.get("counts", {})]
                summary[-1][field] = sum(values) if values else None
            elapsed = [r["elapsed_seconds"] for r in rows if "elapsed_seconds" in r]
            summary[-1]["sample_elapsed_seconds_sum"] = sum(elapsed) if elapsed else None
            summary[-1]["sample_elapsed_measured_n"] = len(elapsed)
            submitted = [r for r in rows if r["status"] == "submitted"]
            if not v40:
                citations = [r["citations"] for r in submitted if "citations" in r]
                summary[-1]["citation_measured_n"] = len(citations)
                for field in ("target", "initial_community", "retrieved"):
                    summary[-1]["cites_" + field + "_n"] = sum(c[field] for c in citations)
            triggers = [r["submit_trigger"] for r in submitted if "submit_trigger" in r]
            summary[-1]["submit_trigger_measured_n"] = len(triggers)
            trigger_names = ("model", "context_replan", "round_limit", "graph_budget", "no_available_query",
                             "repeated_invalid_action")
            if "target_only" in modes:
                trigger_names += ("target_only",)
            for trigger in trigger_names:
                summary[-1]["submit_trigger_" + trigger + "_n"] = triggers.count(trigger)
            if v40:
                first = Counter(r["first_action"] for r in rows if r.get("first_action"))
                summary[-1]["first_actions"] = json.dumps(first, sort_keys=True)
                summary[-1]["direct_predictions"] = first["predict"]
                summary[-1]["forced_predictions"] = sum(trigger != "model" for trigger in triggers)
            failed_predecessors = [
                r["submit_after_failed_tool_round"] for r in submitted
                if "submit_after_failed_tool_round" in r
            ]
            summary[-1]["submit_after_failed_tool_round_n"] = (
                sum(failed_predecessors) if failed_predecessors else None
            )
            if mode in ("coarse_only", "multi"):
                measured = [
                    r["coarse_evidence_delivered"] for r in submitted if "coarse_evidence_delivered" in r
                ]
                summary[-1]["coarse_evidence_measured_n"] = len(measured)
                summary[-1]["coarse_evidence_delivered_n"] = sum(measured)
            # Only submitted rows with the trace field present can qualify as early stops.
            if mode == "multi":
                for source, label in (
                    ("first_fine_request_round", "no_fine_request"),
                    ("first_new_fine_round", "no_new_fine_evidence"),
                ):
                    measured = [r for r in submitted if source in r]
                    stopped = [r for r in measured if r[source] is None]
                    summary[-1].update(
                        {
                            label + "_n": len(stopped),
                            label + "_measured_n": len(measured),
                            label + "_rate": len(stopped) / len(measured) if measured else None,
                        }
                    )
                checkpoints = [
                    r
                    for r in submitted
                    if (r.get("coarse_checkpoint") or {}).get("prediction") in class_set
                ]
                if any("coarse_checkpoint" in r for r in rows):
                    summary[-1].update(
                        coarse_checkpoint_n=len(checkpoints),
                        wrong_to_correct_n=sum(
                            r["coarse_checkpoint"]["prediction"] != r["truth"] and r["correct"]
                            for r in checkpoints
                        ),
                        correct_to_wrong_n=sum(
                            r["coarse_checkpoint"]["prediction"] == r["truth"] and not r["correct"]
                            for r in checkpoints
                        ),
                    )
        candidate_pairs = (
            (("multi", "fine_only"), ("multi", "coarse_only"), ("fine_only", "coarse_only"))
            if v40 else (("multi", "fine_only"),)
        )
        for left, right in candidate_pairs:
            if not {left, right} <= set(modes):
                continue
            pair_targets = [
                t
                for t in targets
                if all(
                    lookup[repeat, m, t]["status"] in METHOD_TERMINAL
                    for m in (left, right)
                )
            ]
            pair = {
                "repeat_id": repeat,
                "left": left,
                "right": right,
                "method_common_n": len(pair_targets),
            }
            for mode in (left, right):
                pair[mode + "_accuracy"] = metrics(
                    [lookup[repeat, mode, t] for t in pair_targets], truth, classes
                )["accuracy"]
            if v40:
                joint = [t for t in targets if all(
                    lookup[repeat, mode, t]["status"] == "submitted" for mode in (left, right)
                )]
                pair["joint_submitted_n"] = len(joint)
                for label, mode in (("left", left), ("right", right)):
                    planned = metrics([lookup[repeat, mode, t] for t in targets], truth, classes)
                    both = metrics([lookup[repeat, mode, t] for t in joint], truth, classes)
                    pair[label + "_planned_accuracy"] = planned["accuracy"]
                    pair[label + "_planned_macro_f1"] = planned["macro_f1"]
                    pair[label + "_joint_accuracy"] = both["accuracy"]
                    pair[label + "_joint_macro_f1"] = both["macro_f1"]
            for field in TOKEN_FIELDS:
                matched = [
                    t
                    for t in targets
                    if all(
                        lookup[repeat, m, t]["status"] == "submitted"
                        and lookup[repeat, m, t]
                        .get("usage", {})
                        .get("complete", {})
                        .get(field, False)
                        and lookup[repeat, m, t]["usage"].get(field) is not None
                        for m in (left, right)
                    )
                ]
                differences = [
                    lookup[repeat, left, t]["usage"][field]
                    - lookup[repeat, right, t]["usage"][field]
                    for t in matched
                ]
                pair[field + "_paired_n"] = len(matched)
                pair[field + "_mean_difference"] = (
                    sum(differences) / len(differences) if differences else None
                )
            paired.append(pair)
    return {"normalized_rows": normalized, "summary_rows": summary, "paired_rows": paired}


def csv_output(path, rows):
    if not rows:
        atomic_bytes(path, b"")
        return
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=sorted({k for r in rows for k in r}))
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8-sig"))


def evaluate(folder, options):
    folder = Path(folder)
    manifest = read_json(folder / "manifest.json")
    labels = read_json(folder / "evaluation_inputs.json")
    labels_hash = digest(labels)
    if labels_hash != manifest["evaluation_input_sha256"]:
        raise ValueError("Evaluation snapshot hash mismatch")
    uri = (folder / "experiment.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        meta = {r["key"]: json.loads(r["value"]) for r in db.execute("SELECT * FROM meta")}
        if meta.get("evaluation_input_sha256") != labels_hash or meta.get("config") != manifest.get(
            "config_hash"
        ):
            raise ValueError(
                "Database, evaluation labels and manifest do not describe the same run"
            )
        modes = options.get("modes") if options.get("modes") is not None else meta["modes"]
        repeats = (
            options.get("repeat_ids")
            if options.get("repeat_ids") is not None
            else meta["repeat_ids"]
        )
        if not set(modes) <= set(meta["modes"]) or not set(repeats) <= set(meta["repeat_ids"]):
            raise ValueError("Unknown modes/repeats")
        targets = [x["fine_id"] for x in labels["targets"]]
        if options.get("targets") is not None:
            chosen_targets = set(options["targets"])
            if len(chosen_targets) != len(options["targets"]) or not chosen_targets <= set(targets):
                raise ValueError("Invalid target filter")
            targets = [t for t in targets if t in chosen_targets]
        if options.get("limit") is not None:
            if type(options["limit"]) is not int or options["limit"] <= 0:
                raise ValueError("limit must be a positive integer")
            targets = targets[: options["limit"]]
        records = []
        capability_usage = usage_for(db, capability_only=True)
        for repeat in repeats:
            for mode in modes:
                for target in targets:
                    key = f"{repeat}:{mode}:{target}"
                    row = db.execute("SELECT status,data FROM tasks WHERE key=?", (key,)).fetchone()
                    if row is None:
                        continue
                    task = json.loads(row["data"])
                    if (task["repeat_id"], task["mode"], task["target_id"], task["status"]) != (
                        repeat,
                        mode,
                        target,
                        row["status"],
                    ):
                        raise ValueError(f"Task key/status mismatch for {key}")
                    records.append(result_for_task(db, key, task, include_trace=False))
    chosen = {"planned_targets": targets, "modes": modes, "repeat_ids": repeats,
              "algorithm": manifest.get("algorithm")}
    result = evaluate_rows(records, labels, chosen)
    selection = digest(chosen)[:16]
    snapshot = digest(
        {
            "manifest": manifest,
            "commit_seq": meta["commit_seq"],
            "records": records,
            "capability_usage": capability_usage,
            "evaluation_version": EVAL_VERSION,
        }
    )[:16]
    output = folder / "evaluations" / selection / snapshot
    write_jsonl(output / "selected_results.jsonl", result["normalized_rows"])
    csv_output(output / "summary.csv", result["summary_rows"])
    csv_output(output / "paired_summary.csv", result["paired_rows"])
    write_json(output / "capability_usage.json", capability_usage)
    write_json(
        output / "eval_config.json",
        dict(
            chosen,
            snapshot_hash=snapshot,
            commit_seq=meta["commit_seq"],
            evaluation_input_sha256=labels_hash,
            evaluation_version=EVAL_VERSION,
            inference_wall_seconds=manifest.get("inference_wall_seconds"),
            cache_isolation=manifest.get("cache_isolation"),
        ),
    )
    print("EVALUATION", output)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="experiment.env")
    p.add_argument("--experiment-dir")
    p.add_argument("--limit", type=int)
    p.add_argument("--modes", nargs="+")
    p.add_argument("--repeat-ids", type=int, nargs="+")
    p.add_argument("--targets", type=int, nargs="+")
    args = p.parse_args()
    c = load_env(args.env)
    if args.experiment_dir:
        c["EVAL_EXPERIMENT_DIR"] = args.experiment_dir
    folder = (
        config_path(c, "EVAL_EXPERIMENT_DIR")
        if c.get("EVAL_EXPERIMENT_DIR")
        else config_path(c, "EXPERIMENT_ROOT") / c["EXPERIMENT_ID"]
    )
    options = {
        "limit": args.limit
        if args.limit is not None
        else int(c["EVAL_LIMIT"])
        if c.get("EVAL_LIMIT")
        else None,
        "modes": args.modes or csv_values(c, "EVAL_MODES") or None,
        "repeat_ids": args.repeat_ids
        if args.repeat_ids is not None
        else [int(x) for x in csv_values(c, "EVAL_REPEAT_IDS")] or None,
        "targets": args.targets,
    }
    evaluate(folder, options)
