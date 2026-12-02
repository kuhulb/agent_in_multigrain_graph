"""Read timing and cost records without filling gaps in historical data."""

from collections import defaultdict
from datetime import datetime
import json
from statistics import mean

import numpy as np

from multigrain.evaluation.metrics import metrics, token_summary
from multigrain.infra.timing import PHASES

TERMINAL = {"submitted", "protocol_failure", "context_failure", "data_failure"}


def read_timing(db):
    sessions, samples = [], defaultdict(list)
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='timing' AND type='table'").fetchone():
        return sessions, samples
    for kind, owner, raw in db.execute(
        "SELECT kind,owner,data FROM timing WHERE kind IN ('session','sample') ORDER BY rowid"
    ):
        row = json.loads(raw)
        if kind == "session":
            sessions.append(row)
        else:
            samples[owner].append(row)
    return sessions, samples


def observed_sum(values):
    present = [value for value in values if value is not None]
    return sum(present) if present else None


def span(start, end):
    if start is None or end is None:
        return None
    delta = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
    return delta if delta >= 0 else None


def sample_cost(intervals, terminal):
    complete = bool(intervals and all(row.get("seconds") is not None for row in intervals))
    known_active = observed_sum(row.get("seconds") for row in intervals)
    active = known_active if complete else None
    end = intervals[-1].get("finished_utc") if intervals and terminal else None
    elapsed = span(intervals[0]["started_utc"], end) if intervals else None
    if complete and terminal and len(intervals) == 1:
        elapsed, gap = active, 0.0
    else:
        gap = max(0.0, elapsed - active) if elapsed is not None and active is not None else None
    return {
        "known_sample_active_seconds": known_active,
        "sample_active_seconds": active,
        "sample_end_to_end_seconds": elapsed if complete and terminal else None,
        "sample_elapsed_with_gaps_seconds": elapsed,
        "sample_recovery_gap_seconds": gap,
        "queue_wait_seconds": observed_sum(row.get("queue_wait_seconds") for row in intervals),
        "timing_complete": complete and terminal,
        "intervals_observed": len(intervals),
        "phase_seconds": {
            key: observed_sum(row.get("phases", {}).get(key) for row in intervals) if complete else None
            for key in PHASES
        },
    }


def run_cost(sessions):
    elapsed = observed_sum(row.get("seconds") for row in sessions)
    complete = bool(sessions and all(row.get("seconds") is not None for row in sessions))
    known = [row for row in sessions if row.get("finished_utc")]
    return {
        "session_count": len(sessions),
        "known_run_active_seconds": elapsed,
        "run_active_seconds": elapsed if complete else None,
        "run_wall_seconds": sessions[0]["seconds"] if complete and len(sessions) == 1 else None,
        "run_elapsed_with_gaps": (
            span(sessions[0]["started_utc"], known[-1]["finished_utc"]) if complete and len(sessions) > 1
            else elapsed if complete else None
        ),
        "sessions": sessions,
    }


def distribution(rows):
    active = [row["sample_active_seconds"] for row in rows if row["sample_active_seconds"] is not None]
    latency = [row["sample_end_to_end_seconds"] for row in rows if row["sample_end_to_end_seconds"] is not None]
    return {
        "samples": len(rows), "observed": len(latency),
        "coverage": len(latency) / len(rows) if rows else None,
        "sample_active_seconds_sum": sum(active) if active else None,
        "sample_end_to_end_seconds_mean": mean(latency) if latency else None,
        "sample_end_to_end_seconds_p50": float(np.percentile(latency, 50)) if latency else None,
        "sample_end_to_end_seconds_p95": float(np.percentile(latency, 95)) if latency else None,
        "queue_wait_seconds_sum": observed_sum(row["queue_wait_seconds"] for row in rows),
        "sample_recovery_gap_seconds_sum": observed_sum(row["sample_recovery_gap_seconds"] for row in rows),
    }


def result_tables(rows, labels, modes, sessions, intervals, search_traces):
    perf, tokens, timing, searches = [], [], [], []
    aggregate_run = run_cost(sessions)
    inference_sessions = [session for session in sessions if not session["capability_only"]]
    declared_modes = {tuple(session["modes"]) for session in inference_sessions}
    inference_run = run_cost(inference_sessions)
    lookup = {row["fine_id"]: row["truth"] for row in labels["targets"]}
    classes = [value["class_id"] for value in labels["classes"]]
    for mode in modes:
        group = [r for r in rows if r["mode"] == mode]
        terminal = [r for r in group if r["status"] in TERMINAL]
        submitted = [r for r in terminal if r["status"] == "submitted"]
        stats = metrics(group, lookup, classes)
        perf.append({
            "mode": mode, "samples": len(group), "completed": len(terminal),
            "completion_rate": len(terminal) / len(group) if group else None,
            "accuracy": stats["accuracy"], "macro_f1": stats["macro_f1"],
        })
        usage = token_summary([r.get("usage", {}) for r in group])
        fields = ("cached_input_tokens", "uncached_input_tokens", "output_tokens", "total_tokens")
        tokens.append({
            "mode": mode, **{key: usage["known_" + key] for key in fields},
            "known_requests_by_field": {key: usage[key + "_known_requests"] for key in fields},
            "requests": sum(r.get("usage", {}).get("attempts", 0) for r in group),
        })
        timing.append({
            "mode": mode,
            "terminal": distribution([sample_cost(intervals.get(r.get("task_key"), ()), True) for r in terminal]),
            "submitted": distribution([sample_cost(intervals.get(r.get("task_key"), ()), True) for r in submitted]),
            "independent_run_seconds": inference_run["run_active_seconds"] if declared_modes == {(mode,)} else None,
        })
        traces = [trace for row in group for trace in search_traces.get(row.get("task_key"), ())]
        known_queries = bool(traces) or any("duplicate_source_queries" in row.get("counts", {}) for row in group)
        searches.append({
            "mode": mode,
            **{field: observed_sum(r.get("counts", {}).get(field) for r in group) for field in (
                "new_fine_nodes", "new_coarse_nodes", "logical_queries", "duplicate_source_queries",
                "invalid_queries", "retrieved_chars", "initial_evidence_chars",
            )},
            "requested_sources": len(traces) if known_queries else None,
            "executions_including_replay": observed_sum(t.get("execution_attempts") for t in traces),
            "successful_sources": sum(t.get("status") in ("ok", "empty", "partial") for t in traces) if known_queries else None,
            "no_new_successful_sources": sum(
                t.get("status") in ("ok", "empty", "partial") and t.get("new_count") == 0 for t in traces
            ) if known_queries else None,
            **{key: observed_sum(t.get(key) for t in traces) for key in (
                "candidate_count", "selected_count", "returned_count", "seen_count", "truncated_count",
            )},
        })
    return {"performance": perf, "tokens": tokens, "timing": timing, "search": searches, "run_timing": aggregate_run}


def read_search_traces(db, owners=None):
    result = defaultdict(list)
    for key, data in db.execute("SELECT key,data FROM events ORDER BY rowid"):
        owner, _ = key.rsplit(":", 1)
        if owners is not None and owner not in owners:
            continue
        result[owner].extend(json.loads(data).get("retrieval", []))
    return result
