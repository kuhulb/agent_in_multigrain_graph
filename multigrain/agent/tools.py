"""Multigrain agent tools."""

from __future__ import annotations

import re
from time import perf_counter

from multigrain.agent.protocol import CallError
from multigrain.agent.state import (
    evidence,
    parse_ref,
    ref,
    remaining,
    source_nodes,
    source_progress,
)
from multigrain.infra.config import integer
from multigrain.infra.timing import timed


def target_similarity(data, state, level, node):
    return float(data["vectors"][level][node] @ data["vectors"]["fine"][state["target_id"]])


def result_shell(call):
    return {
        "ok": False,
        "function": call["name"],
        "by_source": [],
        "new_evidence": [],
        "already_read": [],
        "spent": {"graph_tool_calls": 0, "center_queries": 0, "evidence_chars": 0},
        "state_delta": None,
        "error": None,
    }


def source_result(source, status, *, message=None, total=None, has_more=False, items=(), executed=False):
    return {
        "source": source,
        "status": status,
        "message": message,
        "total_count": total,
        "returned_count": len(items),
        "items": list(items),
        "has_more": has_more,
        "executed": executed,
    }


@timed("tool_execution_seconds")
def query(data, state, start, call, args, c, step, retrieval, trace, limit=None):
    expand = call["name"] == "expand_community"
    field = "community" if expand else "center"
    src = args.get(field) if isinstance(args, dict) else None
    src = src if isinstance(src, str) else None
    if not isinstance(args, dict) or set(args) - {field, "k"} or field not in args:
        raise CallError("invalid_args", "Invalid query center." if not isinstance(args, dict) or field not in args else "Invalid k.")
    k = args.get("k")
    if type(k) is not int or not integer(c, "AGENT_MIN_K", 1, 1) <= k <= integer(c, "AGENT_MAX_K", 10, 1):
        raise CallError("invalid_args", "Invalid k.")
    if src is None or not re.fullmatch(r"[FC]:(0|[1-9][0-9]*)", src):
        raise CallError("invalid_center", "Invalid query center.")
    level = "fine" if src.startswith("F:") else "coarse"
    if expand and level != "coarse":
        raise CallError("invalid_center", f"Cannot expand {src}. Only coarse-grained nodes (C:) can be expanded.")
    mode = start["mode"]
    if (
        (mode == "fine_only" and (expand or level != "fine"))
        or (mode == "coarse_only" and (expand or level != "coarse"))
    ):
        if expand:
            raise CallError("mode_forbidden", f"Cannot expand {src} in this mode. Use Multi for community expansion.")
        allowed = "fine-grained nodes (F:)" if mode == "fine_only" else "coarse-grained nodes (C:)"
        raise CallError("mode_forbidden", f"Cannot search {src} in this mode. Only {allowed} can be searched.")
    if src not in start["first_seen_step"]:
        raise CallError("invalid_center", f"Node {src} has not been seen.")
    _, node = parse_ref(src, data)
    if expand and node == start["home_id"]:
        raise CallError(
            "invalid_center",
            f"Cannot expand {src} because it is the target node's own community. "
            "Search fine-grained neighbors for local evidence, or search coarse-grained neighbors "
            "to discover other relevant communities.",
        )
    result_level = "fine" if expand else level
    trace["granularity"] = result_level
    home = start["home_id"]
    # Use the round's original state so coarse results in this batch cannot allow fine searches yet.
    if (
        mode == "multi" and not start["coarse_search_attempted"]
        and (result_level != "coarse" or node != home)
        and data["coarse_adj"][home]
    ):
        action = "expand" if expand else "search"
        raise CallError(
            "initial_coarse_search_required",
            f"Cannot {action} {src} yet. First search the neighbors of the target coarse-grained node C:{home} "
            f'with search_neighbors, for example [["C:{home}", {k}]]. '
            "Continue with other searches in a later round after receiving those results.",
        )
    progress, progress_key = source_progress(state, level, node, expand)
    if progress_key in progress:
        raise CallError("duplicate_source_query", f"{src} was already queried with this tool. Choose another source or predict.")
    budget = remaining(state, c)
    if not budget["graph_tool_calls"]:
        raise CallError("budget_exhausted", "Search budget exhausted.")
    if mode == "multi" and result_level == "fine" and not budget["fine_grained_queries"]:
        raise CallError(
            "fine_budget_exhausted",
            "Fine-grained query budget exhausted. Search coarse-grained neighbors or predict.",
        )
    candidate_started = perf_counter()
    rows = data["members"][node] if expand else data[level + "_adj"][node]
    candidates = source_nodes(data, level, node, expand)
    trace["candidate_count"] = len(candidates)
    trace["graph_manifest_sha256"] = data.get("manifest_hash")
    trace["execution_attempts"] += 1
    trace["candidate_seconds"] = trace.get("candidate_seconds", 0.0) + (perf_counter() - candidate_started)

    visible = state["seen_fine" if result_level == "fine" else "seen_coarse"]
    seen = set(visible)
    ranked, scores = retrieval.rank(
        state["target_id"], result_level, (call["name"], src), candidates,
        lambda n: target_similarity(data, state, result_level, n), trace,
    )
    if retrieval.settings.debug_candidates and "candidates" not in trace:
        trace["candidates"] = [
            {"ref": ref(result_level, n), **scores[n]} for n in ranked
        ]
    top_k = ranked[:k]
    selected = top_k if limit is None else top_k[:limit]
    trace["selected_count"] = len(top_k)
    trace["truncated_count"] = len(top_k) - len(selected)
    selected_set = set(selected)
    trace["selected"] = [
        {"ref": ref(result_level, n), "delivered": n in selected_set, **scores[n]} for n in top_k
    ]
    status = "partial" if len(selected) < len(top_k) else "ok"
    source_key = f"{'expand' if expand else 'search'}:{level}:{node}"
    if candidates and not selected:
        state["blocked"][source_key] = len(state["first_seen_step"])
        return source_result(src, "context_limited", total=len(candidates), has_more=True), [], []
    state["blocked"].pop(source_key, None)
    if not candidates:
        status = "empty"

    pack_started = perf_counter()
    new, known, items = [], [], []
    for n in selected:
        node_ref = ref(result_level, n)
        item = {"ref": node_ref, "similarity_to_target": scores[n]["semantic_raw"]}
        if not expand:
            item["weight"] = rows[n] if level == "coarse" else 1
        if retrieval.settings.expose_structural_scores_to_agent:
            item.update(semantic_score=scores[n]["semantic_raw"],
                        structural_score=scores[n]["structural_normalized"])
        items.append(item)
        if n in seen:
            known.append({
                "ref": node_ref, "status": "already_read",
                "first_seen_step": state["first_seen_step"][node_ref],
            })
            continue
        entry = evidence(data, state, result_level, n)
        new.append(entry)
        visible.append(n)
        state["first_seen_step"][node_ref] = step
        state["counts"]["retrieved_chars"] += len(entry["text"])
    visible.sort()
    progress[progress_key] = sorted(selected)
    counts = state["counts"]
    counts["graph_tool_calls"] += 1
    counts["returned_relations"] += len(selected)
    counts["seen_relations"] += len(known)
    previous = state.get("last_search_granularity")
    counts["granularity_switches"] += previous is not None and previous != result_level
    state["last_search_granularity"] = result_level
    if expand:
        counts["community_calls"] += 1
        if node not in state["opened_communities"]:
            state["opened_communities"].append(node)
    else:
        counts["center_queries"] += 1
        counts[level + "_center_queries"] += 1
        if node not in state["queried_centers"][level]:
            state["queried_centers"][level].append(node)
        if level == "coarse":
            counts["new_coarse_nodes"] += len(new)
            state["coarse_search_attempted"] = True
            state["coarse_evidence_delivered"] |= bool(new)
    if result_level == "fine":
        state["first_fine_request_round"] = state["first_fine_request_round"] or step
        counts["new_fine_nodes"] += len(new)
        if new:
            state["first_new_fine_round"] = state["first_new_fine_round"] or step
    trace["returned"] = [
        {"ref": ref(result_level, n), "already_read": n in seen, **scores[n]} for n in selected
    ]
    trace["new_count"] = len(new)
    trace["seen_count"] = len(known)
    trace["evidence_chars"] = sum(len(entry["text"]) for entry in new)
    trace["evidence_packing_seconds"] = trace.get("evidence_packing_seconds", 0.0) + (perf_counter() - pack_started)
    return source_result(src, status, total=len(candidates), items=items, executed=True), new, known
