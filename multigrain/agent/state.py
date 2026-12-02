"""Multigrain agent state."""

from __future__ import annotations

import re

from multigrain.agent.protocol import CallError
from multigrain.infra.config import integer


def ref(level, node):
    return ("F:" if level == "fine" else "C:") + str(node)


def parse_ref(value, data):
    if not isinstance(value, str) or not re.fullmatch(r"[FC]:(0|[1-9][0-9]*)", value):
        raise CallError("INVALID_ARGUMENT", "Invalid node reference")
    level = "fine" if value.startswith("F:") else "coarse"
    digits = value[2:]
    count = len(data[level + "_texts"])
    if len(digits) > len(str(count)) or (n := int(digits)) >= count:
        raise CallError("NODE_NOT_FOUND", "Node does not exist")
    return level, n


def evidence(data, state, level, node):
    if level == "fine":
        structure = {
            "degree": len(data["fine_adj"][node]),
            "same_community_as_target": data["mapping"][node] == data["mapping"][state["target_id"]]
            if state["mode"] in ("multi", "coarse_only")
            else None,
        }
        source = "original_title_abstract"
    else:
        row = data["coarse"]["communities"][node]
        structure = {
            "size": row["size"],
            "degree": len(data["coarse_adj"][node]),
            **{k: row["stats"][k] for k in ("density", "ext_deg_frac")},
            "summary_source": row["summary_source"],
            "summary_incomplete": row.get("summary_incomplete", False),
        }
        source = row["summary_source"]
    return {
        "ref": ref(level, node),
        "structure": structure,
        "text": data[level + "_texts"][node],
        "text_source": source,
    }


def remaining(state, c):
    budget = {
        "graph_tool_calls": max(
            0, integer(c, "AGENT_MAX_GRAPH_TOOL_CALLS", 6) - state["counts"]["graph_tool_calls"]
        ),
        "model_rounds": max(
            0, integer(c, "AGENT_MAX_MODEL_ROUNDS", 14, 1) - state["counts"]["model_rounds"]
        ),
        "context_tokens_available": state.get("context_tokens_available"),
    }
    if state["mode"] == "multi":
        counts = state["counts"]
        budget["fine_grained_queries"] = max(
            0, integer(c, "AGENT_MULTI_MAX_FINE_QUERIES", 3)
            - counts["fine_center_queries"] - counts["community_calls"],
        )
    return budget


def source_progress(state, level, node, expand):
    """The presence of a key marks a completed source, even if it delivered no nodes."""
    if expand:
        return state["community_sent"], str(node)
    return state["neighbor_sent"], f"{level}:{node}"


def source_nodes(data, level, node, expand=False):
    """Return all distinct legal candidates in the source graph."""
    values = data["members"][node] if expand else data[level + "_adj"][node]
    return list(dict.fromkeys(values))


def allowed(data, state, c, decision=False):
    tools = ["predict"]
    levels = []
    rem = remaining(state, c)
    if (
        state.get("force_submit_next")
        or rem["model_rounds"] <= (0 if decision else 1)
        or not rem["graph_tool_calls"]
    ):
        return tools, levels
    mode = state["mode"]
    if mode == "multi":
        return ["search_neighbors", "expand_community", "predict"], ["coarse", "fine"]
    count_seen = len(state["seen_fine"]) + len(state["seen_coarse"])

    def available(level, node):
        key = f"search:{level}:{node}"
        progress, source = source_progress(state, level, node, False)
        return (
            source not in progress and state["blocked"].get(key) != count_seen
            and bool(source_nodes(data, level, node))
        )

    if mode == "coarse_only" and any(
        available("coarse", n) for n in state["seen_coarse"]
    ):
        levels.append("coarse")
    if mode == "fine_only" and any(
        available("fine", n) for n in state["seen_fine"]
    ):
        levels.append("fine")
    if levels:
        tools.insert(0, "search_neighbors")
    return tools, levels


def request_tools(data, state, c, schemas, *, decision=False):
    names, levels = allowed(data, state, c, decision)
    return [tool for tool in schemas if tool["function"]["name"] in names], levels


def state_view(data, s, c, new_refs=None):
    tools, levels = allowed(data, s, c)
    result = {
        "mode": s["mode"],
        "allowed_tools": tools,
        "allowed_search_levels": levels,
        "remaining": remaining(s, c),
        "coarse_search_attempted": s["coarse_search_attempted"],
        "coarse_evidence_delivered": s["coarse_evidence_delivered"],
        "max_queries_this_round": min(
            integer(c, "AGENT_MAX_SEARCH_CALLS_PER_ROUND", 4, 1),
            remaining(s, c)["graph_tool_calls"],
        ),
        "context_blocked_sources": sorted(
            k for k, v in s["blocked"].items() if v == len(s["seen_fine"]) + len(s["seen_coarse"])
        ),
    }
    if tools == ["predict"]:
        result.pop("context_blocked_sources", None)
    result["visible_refs" if new_refs is None else "new_refs"] = (
        new_refs
        if new_refs is not None
        else sorted(
            [ref("fine", n) for n in s["seen_fine"]] + [ref("coarse", n) for n in s["seen_coarse"]]
        )
    )
    return result
