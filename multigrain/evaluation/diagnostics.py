"""Offline ranking and trajectory inspection. No model request is available here."""

from collections import Counter
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from multigrain.agent.state import parse_ref, ref, source_nodes
from multigrain.agent.tools import target_similarity
from multigrain.evaluation.costs import read_timing, sample_cost, TERMINAL
from multigrain.graph.artifacts import load_search_data
from multigrain.infra.errors import ConfigFailure
from multigrain.infra.files import digest, read_json
from multigrain.retrieval.cache import PPRCache
from multigrain.retrieval.ranking import Retrieval
from multigrain.retrieval.settings import RetrievalSettings


def _readonly(folder):
    db = sqlite3.connect((Path(folder) / "experiment.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("BEGIN")
    return db


def trajectories(folder, *, modes=None, targets=None, correct=None, include_requests=False):
    folder = Path(folder)
    manifest = read_json(folder / "manifest.json")
    labels = read_json(folder / "evaluation_inputs.json")
    if digest(labels) != manifest["evaluation_input_sha256"]:
        raise ConfigFailure("Inconsistent evaluation labels")
    truth = {x["fine_id"]: x["truth"] for x in labels["targets"]}
    with closing(_readonly(folder)) as db:
        sessions, intervals = read_timing(db)
        samples = {}
        for key, data in db.execute("SELECT key,data FROM tasks ORDER BY rowid"):
            task = json.loads(data)
            mode, target = task["mode"], task["target_id"]
            if (modes is not None and mode not in modes) or (targets is not None and target not in targets):
                continue
            submitted = task["status"] == "submitted"
            outcome = (task.get("prediction") == truth.get(target)) if submitted and target in truth else None
            if correct is not None and correct != outcome:
                continue
            state = task.get("state", {})
            samples[key] = {
                "key": key, "target_id": target, "mode": mode, "repeat_id": task["repeat_id"],
                "prediction": task.get("prediction"), "correct": outcome, "status": task["status"],
                "submit_trigger": task.get("submit_trigger"), "failure_code": task.get("failure_code"),
                "first_action": state.get("first_action"),
                "first_fine_request_round": state.get("first_fine_request_round"),
                "counts": state.get("counts", {}), "events": [],
                "timing": sample_cost(intervals.get(key, ()), task["status"] in TERMINAL),
            }
        for key, data in db.execute("SELECT key,data FROM events ORDER BY rowid"):
            owner, _ = key.rsplit(":", 1)
            if owner in samples:
                samples[owner]["events"].append(json.loads(data))
        if include_requests:
            for record in db.execute("SELECT owner,id,status,step,payload,response,usage FROM requests ORDER BY rowid"):
                if record["owner"] in samples:
                    snapshots = {k: json.loads(record[k]) if record[k] else None
                                 for k in ("payload", "response", "usage")}
                    samples[record["owner"]].setdefault("requests", []).append({
                        **snapshots, "id": record["id"], "status": record["status"], "step": record["step"],
                    })
    diagnostics = []
    for sample in samples.values():
        queries = [query for event in sample["events"] for query in event.get("retrieval", [])]
        levels = [q["granularity"] for q in queries if q.get("status") in ("ok", "partial", "empty")]
        switches = Counter(a + "→" + b for a, b in zip(levels, levels[1:]) if a != b)
        diagnostics.append({
            "mode": sample["mode"], "target_id": sample["target_id"], "repeat_id": sample["repeat_id"],
            "first_action": sample["first_action"], "direct_prediction": sample["first_action"] == "predict",
            "granularities": list(dict.fromkeys(levels)), "switches": dict(switches),
            "expanded_community": any(q["operation"] == "expand_community" and q.get("status") in ("ok", "partial", "empty") for q in queries),
            "requested_k": [q.get("requested_k") for q in queries],
            "source_statuses": dict(Counter(q.get("status", "missing") for q in queries)),
            "termination": sample["submit_trigger"] or sample["failure_code"],
        })
    return {"algorithm": manifest.get("algorithm"), "timing_schema_version": manifest.get("timing_schema_version"),
            "sample_count": len(samples), "samples": list(samples.values()), "search_summary": diagnostics,
            "run_sessions": sessions}


def compare_runs(before, after):
    before, after = Path(before), Path(after)
    old_manifest, new_manifest = (read_json(p / "manifest.json") for p in (before, after))
    if old_manifest.get("evaluation_input_sha256") != new_manifest.get("evaluation_input_sha256"):
        raise ConfigFailure("Run labels or planned target identities differ")
    a = {(r["repeat_id"], r["mode"], r["target_id"]): r for r in trajectories(before)["samples"]}
    b = {(r["repeat_id"], r["mode"], r["target_id"]): r for r in trajectories(after)["samples"]}
    if a.keys() != b.keys():
        raise ConfigFailure("Run sample keys differ")
    table = Counter()
    rows = []
    for key in a:
        left, right = a[key]["correct"], b[key]["correct"]
        label = {
            (True, True): "both_correct", (False, False): "both_wrong",
            (True, False): "correct_to_wrong", (False, True): "wrong_to_correct",
        }.get((left, right), "incomplete")
        table[key[1], label] += 1
        rows.append(dict(repeat_id=key[0], mode=key[1], target_id=key[2], transition=label))
    return {"totals": [{"mode": mode, "transition": label, "n": n} for (mode, label), n in sorted(table.items())],
            "pairs": rows}


def compare_retrieval(cfg, *, target_id=None, center=None, operation="search_neighbors", k=None,
                      semantic_weight=None, history=None):
    if history is not None:
        if history.get("algorithm") not in ("multigrain-agent-v4.5", "multigrain-agent-v4.5.1", "multigrain-agent-v4.5.2") or not history.get("graph_manifest_sha256"):
            return {"comparable": False, "reason": "Historical trace cannot verify a complete candidate pool"}
        target_id, center, operation, k = (history.get(key) for key in (
            "target_id", "center_id", "operation", "requested_k",
        ))
        if not history.get("execution_attempts"):
            return {"comparable": False, "reason": "The source did not execute"}
    graph = load_search_data(cfg.path(cfg.dataset.graph))
    if history is not None and graph["manifest_hash"] != history["graph_manifest_sha256"]:
        return {"comparable": False, "reason": "Graph/embedding manifest does not match the trace"}
    if type(target_id) is not int or not 0 <= target_id < len(graph["fine_texts"]):
        raise ConfigFailure("Invalid original target ID")
    if type(k) is not int or not cfg.search.min_k <= k <= cfg.search.max_k:
        raise ConfigFailure("Invalid query k")
    level, node = parse_ref(center, graph)
    expand = operation == "expand_community"
    if operation not in ("search_neighbors", "expand_community") or (expand and level != "coarse"):
        raise ConfigFailure("Invalid operation or center for expansion")
    pool = source_nodes(graph, level, node, expand)
    level = "fine" if expand else level
    settings = RetrievalSettings.from_config(cfg.engine())
    if semantic_weight is not None:
        settings = RetrievalSettings.from_config(
            cfg.with_overrides({"retrieval": {"semantic_weight": semantic_weight}}).engine()
        )
    target = {"target_id": target_id}
    ranking = {}
    for method in ("semantic", "semantic_ppr"):
        trace = {}
        ranked = Retrieval(graph, replace(settings, mode=method, expose_structural_scores_to_agent=False),
                           PPRCache(graph) if method == "semantic_ppr" else None)
        started = perf_counter()
        order, score = ranked.rank(target_id, level, (operation, center), pool,
                                   lambda n: target_similarity(graph, target, level, n), trace)
        ranking[method] = {"top_k": [{"ref": ref(level, n), **score[n]} for n in order[:k]],
                           "seconds": perf_counter() - started, **trace}
        if method == "semantic_ppr":
            ties = Counter(s["fusion_score"] for s in score.values())
            ranking[method]["tied_candidates"] = sum(n for n in ties.values() if n > 1)
            ranking[method]["tied_fraction"] = ranking[method]["tied_candidates"] / len(pool) if pool else None
    first, second = ([row["ref"] for row in ranking[m]["top_k"]] for m in ("semantic", "semantic_ppr"))
    set_a, set_b = set(first), set(second)
    return {
        "comparable": True, "graph_manifest_sha256": graph["manifest_hash"],
        "target_id": target_id, "center": center, "operation": operation, "granularity": level, "k": k,
        "semantic_weight": settings.semantic_weight, "candidate_count": len(pool),
        "candidate_bucket": str(len(pool)) if len(pool) < 3 else "3+",
        "set_changed": set_a != set_b, "order_changed_with_same_set": set_a == set_b and first != second,
        "jaccard": len(set_a & set_b) / len(set_a | set_b) if set_a or set_b else 1.0,
        "replaced_nodes": len(set_a - set_b), **ranking,
    }
