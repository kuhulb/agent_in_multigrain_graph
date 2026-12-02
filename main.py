"""Online node classification. Reads a finished graph; never builds one or evaluates."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
import copy
import csv
import errno
import json
from pathlib import Path
import random
import re
import traceback
import sqlite3
import subprocess
import time
import uuid
from threading import Lock

from retrieval import PPRCache, Retrieval, RetrievalError, RetrievalSettings

from experiment_io import (
    AGENT_ALGORITHM,
    VERSION,
    ConfigFailure,
    ContextFailure,
    RetryLater,
    StageBusy,
    Store,
    api_runtime,
    bounded_jobs,
    boolean,
    config_path,
    csv_values,
    digest,
    file_hash,
    integer,
    ordered_json,
    load_env,
    process_lock,
    public_config,
    record_launch,
    read_json,
    reason_issue,
    request_model,
    stage_fingerprint,
    thinking_params,
    write_json,
    worker_count,
)

MODES = {"fine_only", "coarse_only", "multi"}
TARGET_SPLITS = ("train", "val", "test")
AGENT_TOOL_CHOICE = "required"
AGENT_THINKING = {"thinking": {"type": "disabled"}}
RETRY_PROMPT = "Invalid tool arguments. Call an available tool with valid JSON arguments."
SEARCH_RETRY_PROMPT = "Invalid search arguments. Provide search as a list of [node ID, k] pairs."
PREDICTION_RETRY_PROMPT = "Invalid prediction. Select a valid candidate class."
NORMALIZATION_VERSION = "search-pairs-v1"
MODE_STRATEGIES = {
    "fine_only": (
        "Use the target node's text as the primary evidence. Neighboring nodes provide supplementary "
        "evidence and may have different topics from the target node.\n\n"
        "If the available evidence is sufficient, predict directly. Otherwise, search the fine-grained "
        "graph for additional evidence.\n\n"
        "Reassess the available evidence after each search. Predict as soon as the evidence is sufficient."
    ),
    "coarse_only": (
        "Use the target node's text as the primary evidence. Communities provide supplementary evidence "
        "and may contain different topics from the target node.\n\n"
        "If the available evidence is sufficient, predict directly. Otherwise, search the coarse-grained "
        "graph for additional evidence.\n\n"
        "Reassess the available evidence after each search. Predict as soon as the evidence is sufficient."
    ),
    "multi": (
        "Use the target node's text as the primary evidence. Other nodes provide supplementary evidence "
        "and may have different topics from the target node.\n\n"
        "If the available evidence is sufficient, predict directly. Otherwise, first search the "
        "coarse-grained graph for additional evidence.\n\n"
        "Reassess the available evidence after each search. If further coarse-grained searches are "
        "unlikely to provide useful evidence, explore the fine-grained graph.\n\n"
        "Predict as soon as the evidence is sufficient."
    ),
}


def system_prompt(classes, mode):
    labels = "\n".join(f"{row['class_id']}: {row['name']}" for row in classes)
    return (
        "Your task is to classify the target node into one of the candidate classes.\n\n"
        f"{MODE_STRATEGIES[mode]}\n\n"
        "Provide a brief reason in English for each action.\n\n"
        f"Candidate classes:\n{labels}"
    )


class CallError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def tool_schemas(classes, c=None, *, mode):
    c = c or {}
    if mode not in MODES:
        raise ValueError(f"Unknown Stage 2 mode: {mode}")
    subject, references, distance = {
        "fine_only": ("fine-grained nodes", "fine-grained node IDs (F:)", "within the graph"),
        "coarse_only": ("coarse-grained nodes", "coarse-grained node IDs (C:)", "within the graph"),
        "multi": ("nodes", "fine-grained (F:) or coarse-grained (C:) node IDs", "within the same graph"),
    }[mode]
    variant = c.get("AGENT_SEARCH_SCHEMA_VARIANT", "prefix_items")
    if variant not in ("prefix_items", "simplified"):
        raise ConfigFailure("Invalid AGENT_SEARCH_SCHEMA_VARIANT.")
    minimum = integer(c, "AGENT_MIN_K", 1, 1)
    maximum = integer(c, "AGENT_MAX_K", 10, 1)

    def search_schema(description):
        pair = {"type": "array", "minItems": 2, "maxItems": 2}
        if variant == "prefix_items":
            pair.update(prefixItems=[
                {"type": "string"},
                {"type": "integer", "minimum": minimum, "maximum": maximum},
            ], items=False)
        else:
            pair["items"] = {}
            description += f" k must be an integer from {minimum} to {maximum}."
        return {
            "type": "array", "description": description, "minItems": 1,
            "maxItems": integer(c, "AGENT_MAX_SEARCH_CALLS_PER_ROUND", 4, 1),
            "items": pair,
        }

    def schema(name, description, field, definition, reason):
        return {
            "type": "function",
            "function": {
                "name": name, "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        field: definition,
                        "reason": {"type": "string", "description": reason},
                    },
                    "required": [field, "reason"], "additionalProperties": False,
                },
            },
        }

    rank_description = (
        "relevance to the target node"
        if RetrievalSettings.from_config(c).mode == "target_ppr"
        else "cosine similarity to the target node"
    )
    description = f"Retrieve 1-hop neighbors of previously seen {subject}, ranked by {rank_description}. "
    if mode == "multi":
        description += "F: denotes a fine-grained node and C: denotes a coarse-grained node. "
    description += (
        "Previously seen nodes are referenced by ID without repeating their text. Repeated searches "
        "retrieve the next ranked neighbors not yet returned for that node."
    )
    tools = [schema(
        "search_neighbors", description, "search",
        search_schema(
            f"A list of [node ID, k] pairs. Use {references} seen before this round. "
            "Each pair retrieves up to k neighbors, including previously seen neighbors. Choose k "
            "according to the evidence needed and node degree. Generally use smaller k farther "
            f"from the starting point {distance}."
        ),
        "Briefly explain what evidence is missing and why these searches may help.",
    )]
    if mode == "multi":
        tools.append(schema(
            "expand_community",
            "Retrieve fine-grained member nodes of previously seen coarse-grained nodes, ranked by "
            f"{rank_description}. Previously seen nodes are referenced by ID without "
            "repeating their text. Repeated searches retrieve the next ranked members not yet returned for that node.",
            "search", search_schema(
                "A list of [node ID, k] pairs. Use coarse-grained node IDs (C:) seen before this round. "
                "Each pair retrieves up to k member nodes, including previously seen members. Choose k "
                "according to the evidence needed and community size."
            ),
            "Briefly explain why more detailed evidence from these communities is needed.",
        ))
    tools.append(schema(
        "predict", "Predict the class of the target node based on the available evidence and finish the task.",
        "prediction", {"type": "string", "enum": [row["class_id"] for row in classes],
                       "description": "The predicted class ID."},
        "Briefly explain the evidence supporting the prediction.",
    ))
    return tools


def load_search_data(folder):
    import numpy as np

    folder = Path(folder)
    manifest = read_json(folder / "build_manifest.json")
    if manifest.get("status") != "ready" or manifest.get("schema_version") != VERSION:
        raise ValueError(
            "A finished schema-v3 graph build is required; run build_coarse_graph.py separately"
        )
    for artifact in manifest["artifacts"]:
        p = (folder / artifact["path"]).resolve()
        if not p.is_relative_to(folder.resolve()) or file_hash(p) != artifact["sha256"]:
            raise ValueError(f"Artifact invalid: {artifact['path']}")
    raw = read_json(folder / "artifacts/raw_graph.json")
    coarse = read_json(folder / "artifacts/coarse_graph.json")
    if (
        coarse["graph_sha256"] != raw["graph_sha256"]
        or manifest["source_graph_sha256"] != raw["graph_sha256"]
    ):
        raise ValueError("Graph identity mismatch")
    n = len(raw["papers"])
    k = len(coarse["communities"])
    if len(coarse["node_to_coarse"]) != n or any(
        type(x) is not int or not 0 <= x < k for x in coarse["node_to_coarse"]
    ):
        raise ValueError("Invalid coarse mapping")
    coarse_adj = [{} for _ in range(k)]
    for e in coarse["coarse_edges"]:
        coarse_adj[e["u"]][e["v"]] = e["weight"]
        coarse_adj[e["v"]][e["u"]] = e["weight"]
    members = [[] for _ in range(k)]
    for node, community in enumerate(coarse["node_to_coarse"]):
        members[community].append(node)
    meta = read_json(folder / "embeddings/embedding_meta.json")
    expected_revision = manifest.get("model_settings", {}).get("embedding_revision")
    if expected_revision and meta.get("model_revision") != expected_revision:
        raise ValueError("Embedding model revision does not match the graph manifest")
    vectors = {}
    for kind, count in [("fine", n), ("coarse", k)]:
        parts = sorted([x for x in meta["files"] if x["kind"] == kind], key=lambda x: x["start"])
        cursor = 0
        arrays = []
        for part in parts:
            if part["start"] != cursor:
                raise ValueError("Noncontiguous embedding rows")
            arr = np.load(folder / part["path"], allow_pickle=False)
            if (
                arr.ndim != 2 or arr.shape[1] == 0 or arr.shape[0] != part["end"] - cursor
                or list(arr.shape) != part["shape"] or not np.issubdtype(arr.dtype, np.floating)
                or not np.isfinite(arr).all()
            ):
                raise ValueError(f"Invalid {kind} vector block")
            arrays.append(arr)
            cursor = part["end"]
        if cursor != count or not arrays:
            raise ValueError(f"Incomplete {kind} vectors")
        vectors[kind] = np.concatenate(arrays)
        if not np.allclose(np.linalg.norm(vectors[kind], axis=1), 1, atol=1e-4):
            raise ValueError(f"Unnormalized {kind} vectors (including zero-norm rows)")
    if vectors["fine"].shape[1] != vectors["coarse"].shape[1]:
        raise ValueError("Fine and coarse embedding dimensions do not match")
    from build_coarse_graph import fine_text

    return {
        "raw": raw,
        "coarse": coarse,
        "manifest": manifest,
        "manifest_hash": digest(manifest),
        "fine_adj": raw["fine_adj"],
        "coarse_adj": coarse_adj,
        "members": members,
        "fine_texts": [fine_text(p) for p in raw["papers"]],
        "coarse_texts": [
            x["summary"] + "\nKeywords: " + ", ".join(x["keywords"]) for x in coarse["communities"]
        ],
        "vectors": vectors,
        "mapping": coarse["node_to_coarse"],
    }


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
    return {
        "graph_tool_calls": max(
            0, integer(c, "AGENT_MAX_GRAPH_TOOL_CALLS", 6) - state["counts"]["graph_tool_calls"]
        ),
        "model_rounds": max(
            0, integer(c, "AGENT_MAX_MODEL_ROUNDS", 14, 1) - state["counts"]["model_rounds"]
        ),
        "context_tokens_available": state.get("context_tokens_available"),
    }


def source_progress(state, level, node, expand):
    if expand:
        return state["community_sent"], str(node)
    return state["neighbor_sent"], f"{level}:{node}"


def source_nodes(data, state, level, node, expand=False):
    values = data["members"][node] if expand else data[level + "_adj"][node]
    progress, key = source_progress(state, level, node, expand)
    sent = set(progress.get(key, ()))
    return [n for n in values if n not in sent]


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
    count_seen = len(state["seen_fine"]) + len(state["seen_coarse"])

    def available(kind, level, node, expand=False):
        key = f"{kind}:{level}:{node}"
        return state["blocked"].get(key) != count_seen and bool(
            source_nodes(data, state, level, node, expand)
        )

    if mode in ("coarse_only", "multi") and any(
        available("search", "coarse", n) for n in state["seen_coarse"]
    ):
        levels.append("coarse")
    if mode in ("fine_only", "multi") and any(
        available("search", "fine", n) for n in state["seen_fine"]
    ):
        levels.append("fine")
    if levels:
        tools.insert(0, "search_neighbors")
    if mode == "multi" and any(
        available("expand", "coarse", n, True) for n in state["seen_coarse"]
    ):
        tools.insert(-1, "expand_community")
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


def make_sample_state(data, target, mode, classes, c, counter=None, *, repeat=0, schemas=None):
    home = data["mapping"][target] if mode in ("coarse_only", "multi") else None
    s = {
        "mode": mode,
        "target_id": target,
        "home_id": home,
        "seen_fine": [target],
        "seen_coarse": [home] if home is not None else [],
        "neighbor_sent": {},
        "community_sent": {},
        "opened_communities": [],
        "queried_centers": {"fine": [], "coarse": []},
        "first_seen_step": {ref("fine", target): 0},
        "coarse_search_attempted": False,
        "coarse_evidence_delivered": False,
        "first_fine_request_round": None,
        "first_new_fine_round": None,
        "blocked": {},
        "force_submit_next": False,
        "counts": {
            "tool_ok_rounds": 0,
            "invalid_queries": 0,
            "empty_queries": 0,
            "skipped_queries": 0,
            "tool_partial_rounds": 0,
            "tool_failed_rounds": 0,
            "rounds_with_new_evidence": 0,
            "model_rounds": 0,
            "graph_tool_calls": 0,
            "center_queries": 0,
            "coarse_center_queries": 0,
            "fine_center_queries": 0,
            "community_calls": 0,
            "retrieved_chars": 0,
            "new_fine_nodes": 0,
            "new_coarse_nodes": 0,
            "returned_relations": 0,
            "seen_relations": 0,
            "duplicate_queries": 0,
            "granularity_switches": 0,
            "target_chars": len(data["fine_texts"][target]),
        },
        "messages": [],
        "status": "running",
    }
    target_evidence = evidence(data, s, "fine", target)
    target_degree = target_evidence["structure"]["degree"] if mode != "coarse_only" else None
    blocks = [node_text(f"Target node {target_evidence['ref']}", target_evidence["text"],
                        degree=target_degree)]
    community = None
    if home is not None:
        community = evidence(data, s, "coarse", home)
        community["similarity_to_target"] = target_similarity(data, s, "coarse", home)
        s["first_seen_step"][community["ref"]] = 0
        blocks.append(node_text(
            f"Target community {community['ref']}", community["text"],
            degree=community["structure"]["degree"], members=community["structure"]["size"],
            similarity=community["similarity_to_target"],
        ))
    s["initial_evidence"] = {"target": target_evidence, "community": community}
    s["counts"]["initial_evidence_chars"] = len(target_evidence["text"]) + (
        len(community["text"]) if community else 0
    )
    blocks.append(f"Remaining budget: {remaining(s, c)['graph_tool_calls']}")
    s["messages"] = [
        {"role": "system", "content": system_prompt(classes, mode)},
        {"role": "user", "content": "\n\n".join(blocks)},
    ]
    if counter is not None:
        schemas = schemas or tool_schemas(classes, c, mode=mode)
        tools, _ = request_tools(data, s, c, schemas)
        payload = sample_payload(c, s, tools, s["messages"], repeat=repeat)
        limit = context_input_limit(c)
        room = limit - counter(s["messages"], tools, payload=payload)
        if room < 0 and len(tools) > 1:
            tools = prediction_only(schemas)
            payload = sample_payload(c, s, tools, s["messages"], repeat=repeat)
            room = limit - counter(s["messages"], tools, payload=payload)
            s["force_submit_next"] = True
        s["context_tokens_available"] = room
    return s


def parse_calls(message, history=()):
    if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
        raise CallError("PROTOCOL_INVALID", "Invalid assistant message.")
    values = message.get("tool_calls")
    if not isinstance(values, list) or not values:
        raise CallError("NO_TOOL_CALLS", "No native tool calls.")
    ids = {call["id"] for entry in history for call in entry.get("tool_calls", [])}
    calls = []
    for index, item in enumerate(values):
        field = item.get("function") if isinstance(item, dict) else None
        if not isinstance(field, dict) or item.get("type", "function") != "function":
            raise CallError("PROTOCOL_INVALID", "Invalid native tool call.")
        call_id = item.get("id")
        name = field.get("name")
        if not isinstance(call_id, str) or not call_id.strip() or call_id in ids:
            raise CallError("PROTOCOL_INVALID", "Invalid or duplicate tool call ID.")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise CallError("PROTOCOL_INVALID", "Invalid tool name.")
        ids.add(call_id)
        supplied = field.get("arguments")
        if isinstance(supplied, dict):
            supplied = ordered_json(supplied)
        call = {"id": call_id, "name": name, "arguments": supplied, "raw_arguments": supplied, "index": index}
        args = arguments(call)
        reason = args.get("reason")
        call.update(reason=reason if isinstance(reason, str) else None, reason_issue=reason_issue(args),
                    reason_first=next(iter(args), None) == "reason")
        calls.append(call)
    return calls


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            previous = result[key]
            if type(previous) is not type(value) or ordered_json(previous) != ordered_json(value):
                raise ValueError("Conflicting duplicate JSON key.")
        result[key] = value
    return result


def arguments(call):
    def invalid_constant(_):
        raise ValueError("Invalid JSON constant")

    try:
        value = json.loads(call["arguments"], parse_constant=invalid_constant, object_pairs_hook=unique_object)
    except (ValueError, TypeError, RecursionError) as error:
        raise CallError("INVALID_ARGUMENT", "Arguments must be valid JSON.") from error
    if not isinstance(value, dict):
        raise CallError("INVALID_ARGUMENT", "Arguments must be a JSON object.")
    return value


def validate_prediction(args, classes):
    prediction = args.get("prediction")
    if set(args) - {"prediction", "reason"} or prediction not in [x["class_id"] for x in classes]:
        raise CallError("INVALID_PREDICTION", "Prediction requires a valid class ID.")
    return prediction


def tool_response(raw, history):
    try:
        choice = raw["choices"][0]
        if choice.get("finish_reason") == "length":
            raise CallError("OUTPUT_TRUNCATED", "Output token limit reached.")
        message = choice["message"]
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise CallError("PROTOCOL_INVALID", "Invalid assistant response.") from error
    return message, parse_calls(message, history)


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


def query(data, state, start, call, args, c, step, used, retrieval, trace, limit=None):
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
        raise CallError("invalid_center", "Invalid query center.")
    mode = start["mode"]
    if (
        (mode == "fine_only" and (expand or level != "fine"))
        or (mode == "coarse_only" and (expand or level != "coarse"))
    ):
        raise CallError("mode_forbidden", "Invalid query center.")
    if src not in start["first_seen_step"]:
        raise CallError("invalid_center", f"Node {src} has not been seen.")
    _, node = parse_ref(src, data)
    key = (call["name"], src)
    if key in used:
        raise CallError("duplicate", f"Duplicate query for {src}.")
    used.add(key)

    rows = data["members"][node] if expand else data[level + "_adj"][node]
    progress, progress_key = source_progress(state, level, node, expand)
    candidates = source_nodes(data, state, level, node, expand)
    result_level = "fine" if expand else level
    trace.update(granularity=result_level, candidate_count=len(candidates))
    if not candidates and progress_key in progress:
        return source_result(src, "exhausted", total=len(rows)), [], []
    if not remaining(state, c)["graph_tool_calls"]:
        raise CallError("budget_exhausted", "Search budget exhausted.")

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
    selected = ranked[:k if limit is None else min(k, limit)]
    status = "partial" if len(selected) < min(k, len(candidates)) else "ok"
    source_key = f"{'expand' if expand else 'search'}:{level}:{node}"
    if candidates and not selected:
        state["blocked"][source_key] = len(state["first_seen_step"])
        return source_result(src, "context_limited", total=len(rows), has_more=True), [], []
    state["blocked"].pop(source_key, None)
    if not candidates:
        status = "empty"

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
    progress[progress_key] = sorted(set(progress.get(progress_key, [])) | set(selected))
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
    return source_result(
        src, status, total=len(rows), has_more=bool(source_nodes(data, state, level, node, expand)),
        items=items, executed=True,
    ), new, known


def assistant_message(raw_message, calls):
    message = {
        "role": "assistant",
        "content": raw_message.get("content"),
        "tool_calls": [
            {
                "id": call["id"], "type": "function",
                "function": {"name": call["name"], "arguments": call.get("history_arguments") or call["arguments"]},
            }
            for call in calls
        ],
    }
    if "reasoning_content" in raw_message:
        message["reasoning_content"] = raw_message["reasoning_content"]
    return message


def node_text(header, text, *, degree=None, members=None, similarity=None, initial=True):
    fields = []
    if similarity is not None and not initial:
        fields.append(f"Similarity: {similarity:.3f}")
    if degree is not None:
        fields.append(f"Degree: {degree}")
    if members is not None:
        fields.append(f"Members: {members}")
    if similarity is not None and initial:
        fields.append(f"Similarity: {similarity:.3f}")
    body = ["  " + line for line in text.split("\n")]
    return "\n".join([header, *fields, "Text:", *body])


def render_tool_result(result):
    if result.get("accepted"):
        return "Prediction accepted."
    if result.get("status") == "skipped_after_predict":
        return "Skipped because a prediction was accepted."
    expand = result["function"] == "expand_community"
    plural = "members" if expand else "neighbors"
    fresh = {entry["ref"]: entry for entry in result["new_evidence"]}
    blocks = []
    if result["error"]:
        blocks.append(result["error"]["message"])
    for row in result["by_source"]:
        source = row["source"]
        if row["total_count"] is None:
            blocks.append(row["message"])
            continue
        sections = [f"{plural.capitalize()} of {source}"]
        for item in row["items"]:
            node_ref = item["ref"]
            entry = fresh.pop(node_ref, None)
            if entry is None:
                content = f"{node_ref} (seen)"
                if "semantic_score" in item:
                    content += f"\nSimilarity: {item['semantic_score']:.3f}"
            else:
                content = node_text(
                    node_ref, entry["text"], degree=entry["structure"]["degree"],
                    members=entry["structure"].get("size"),
                    similarity=item["similarity_to_target"], initial=False,
                )
            if "structural_score" in item:
                header, newline, body = content.partition("\n")
                content = f"{header}\nPPR rank (0–1): {item['structural_score']:.3f}{newline}{body}"
            sections.append(content)
        status = row["status"]
        if status in ("exhausted", "empty"):
            sections.append(f"No remaining {plural}.")
        if status == "partial":
            sections.append("Partial results due to context capacity.")
        elif status == "context_limited":
            sections.append("Insufficient context capacity.")
        if status not in ("exhausted", "empty"):
            sections.append(f"Remaining {plural}: {row['remaining']}")
        blocks.extend(sections)
    blocks.append(f"Remaining budget: {result['budget']}")
    return "\n\n".join(blocks)


def tool_messages(calls, results):
    return [
        {"role": "tool", "tool_call_id": call["id"], "content": render_tool_result(result)}
        for call, result in zip(calls, results, strict=True)
    ]


def canonical_node(value):
    if isinstance(value, str) and value[:2] in ("f:", "c:"):
        return value[:1].upper() + value[1:]
    return value


def normalize_search(args, name):
    """Convert only unambiguous expressions; preserve item order and invalid item positions."""
    aliases = ("node", "center", "community")
    tags = set()

    def error_item(value):
        return {"_pair_error": True, "_raw_pair": value}

    def item(value):
        if isinstance(value, list):
            if len(value) != 2:
                return error_item(value)
            node, k = value
        elif isinstance(value, dict):
            if set(value) - {*aliases, "k"} or "k" not in value:
                return error_item(value)
            nodes = [canonical_node(value[a]) for a in aliases if a in value]
            if not nodes or any(type(n) is not type(nodes[0]) or n != nodes[0] for n in nodes):
                return error_item(value)
            node, k = nodes[0], value["k"]
            tags.add("object_item")
        else:
            return error_item(value)
        if not isinstance(node, str):
            return error_item(value)
        normalized = canonical_node(node)
        if normalized != node:
            tags.add("prefix_case")
        return [normalized, k]

    def sequence(value, *, search):
        if not isinstance(value, list) or not value:
            raise CallError("INVALID_SEARCH", "Invalid search arguments.")
        if search and len(value) == 2 and isinstance(value[0], str):
            tags.add("single_pair")
            value = [value]
        return [item(entry) for entry in value]

    if set(args) - {"reason", "search", "queries", *aliases, "k"}:
        raise CallError("INVALID_SEARCH", "Invalid search arguments.")
    forms = []
    if "search" in args:
        forms.append(sequence(args["search"], search=True))
    if "queries" in args:
        tags.add("queries_alias")
        forms.append(sequence(args["queries"], search=False))
    if any(key in args for key in (*aliases, "k")):
        tags.add("flat")
        flat = item({key: value for key, value in args.items() if key in (*aliases, "k")})
        if isinstance(flat, dict):
            raise CallError("INVALID_SEARCH", "Invalid search arguments.")
        forms.append([flat])
    if not forms:
        raise CallError("INVALID_SEARCH", "Invalid search arguments.")
    pairs = forms[0]
    if len(forms) > 1:
        # Combining expressions requires complete, identically typed ordered actions.
        if any(any(isinstance(p, dict) for p in form) for form in forms) or any(
            ordered_json(form) != ordered_json(pairs) for form in forms[1:]
        ):
            raise CallError("INVALID_SEARCH", "Ambiguous search arguments.")
        tags.add("equivalent_forms")
    field = "community" if name == "expand_community" else "center"
    queries = [
        {"_pair_error": True} if isinstance(pair, dict) else {field: pair[0], "k": pair[1]}
        for pair in pairs
    ]
    # k validation and graph permissions remain per-source execution checks.
    has_shape_errors = any(isinstance(pair, dict) for pair in pairs)
    if has_shape_errors:
        tags.add("invalid_pair")
    direct = not tags and set(args) <= {"search", "reason"}
    normalized = {"search": [pair["_raw_pair"] if isinstance(pair, dict) else pair for pair in pairs]}
    if "reason" in args:
        normalized["reason"] = args["reason"]
    return {
        "normalized_arguments": normalized, "queries": queries,
        "normalization_types": sorted(tags), "standard_protocol": direct,
        "structural_count": sum("_pair_error" not in q for q in queries),
        "history_arguments": None if direct else ordered_json(normalized),
    }


def prepare_search(call):
    if "normalized_arguments" in call:
        return call
    normalized = normalize_search(arguments(call), call["name"])
    call.update(normalized)
    return call


def graph_queries(args, name="search_neighbors"):
    return normalize_search(args, name)["queries"]


def context_input_limit(c):
    return (
        integer(c, "AGENT_CONTEXT_WINDOW_TOKENS", minimum=1)
        - integer(c, "AGENT_MAX_OUTPUT_TOKENS", 2048, 1)
        - integer(c, "AGENT_CONTEXT_SAFETY_TOKENS", 256)
    )


def pack_tool_batch(data, start, assistant, calls, c, counter, schemas, *, repeat=0,
                    retrieval=None, diagnostics=None):
    """Fit paired tool replies by replaying only the requested sources on fresh state."""
    messages = start["messages"]
    step = start["counts"]["model_rounds"]
    per_round = integer(c, "AGENT_MAX_SEARCH_CALLS_PER_ROUND", 4, 1)
    limit = context_input_limit(c)
    retrieval = retrieval or Retrieval(data, RetrievalSettings.from_config(c))
    retrieval.rankings.clear()
    diagnostics = diagnostics if diagnostics is not None else {}
    parsed = []
    for call in calls:
        if call["name"] not in ("search_neighbors", "expand_community"):
            raise CallError("UNDISCLOSED_TOOL", "Called a tool not disclosed this round.")
        prepare_search(call)
        parsed.append((call["queries"], None))
    msg = assistant_message(assistant, calls)
    caps = {}
    while True:
        state = copy.deepcopy(start)
        results = []
        used = set()
        position = 0
        delivered = []
        for call_index, (call, (queries, error)) in enumerate(zip(calls, parsed)):
            result = result_shell(call)
            result["error"] = error
            state["counts"]["invalid_queries"] += error is not None
            for item_index, args in enumerate(queries):
                position += 1
                key = (call_index, item_index)
                center = args.get("center", args.get("community"))
                trace = diagnostics.setdefault(key, {
                    "experiment_id": c.get("EXPERIMENT_ID"), "algorithm": AGENT_ALGORITHM,
                    "retrieval_mode": retrieval.settings.mode, "mode": start["mode"],
                    "target_id": start["target_id"], "center_id": (
                        center if isinstance(center, str) and len(center) < 40 else None
                    ),
                    "operation": call["name"], "call_index": call_index, "item_index": item_index,
                    "requested_k": args.get("k") if type(args.get("k")) is int else None,
                })
                trace.update(returned=[], returned_count=0, new_count=0)
                try:
                    if "_pair_error" in args:
                        raise CallError("invalid_args", "Invalid search pair. Expected [node ID, k].")
                    if position > per_round:
                        raise CallError("round_limit", "Round query limit reached.")
                    row, new, known = query(
                        data, state, start, call, args, c, step, used, retrieval, trace, caps.get(key),
                    )
                except RetrievalError as error:
                    trace.update(status="retrieval_error", error_code=error.code, error=str(error))
                    if error.ppr is not None:
                        trace["ppr"] = error.ppr
                    raise
                except CallError as invalid:
                    row = source_result(trace["center_id"], invalid.code, message=str(invalid))
                    new, known = [], []
                trace.update(status=row["status"], returned_count=row["returned_count"],
                             error=row["message"])
                result["by_source"].append(row)
                result["new_evidence"].extend(new)
                result["already_read"].extend(known)
                if row["items"]:
                    delivered.append((key, row["returned_count"]))
                if row["executed"]:
                    result["spent"]["graph_tool_calls"] += 1
                    result["spent"]["center_queries"] += call["name"] == "search_neighbors"
                    result["spent"]["evidence_chars"] += sum(len(e["text"]) for e in new)
                counts = state["counts"]
                if row["status"] in ("invalid_center", "invalid_args", "mode_forbidden", "duplicate"):
                    counts["invalid_queries"] += 1
                    counts["duplicate_queries"] += row["status"] == "duplicate"
                elif row["status"] in ("budget_exhausted", "round_limit", "context_limited"):
                    counts["skipped_queries"] += 1
                elif row["status"] in ("exhausted", "empty"):
                    counts["empty_queries"] += 1
            result["ok"] = any(r["executed"] or r["status"] == "exhausted" for r in result["by_source"])
            results.append(result)
        budget = remaining(state, c)["graph_tool_calls"]
        for call, result in zip(calls, results):
            expand = call["name"] == "expand_community"
            result["budget"] = budget
            for row in result["by_source"]:
                if row["total_count"] is not None:
                    level, node = parse_ref(row["source"], data)
                    row["remaining"] = len(source_nodes(data, state, level, node, expand))
                    row["has_more"] = bool(row["remaining"])

        new_refs = sorted(state["first_seen_step"].keys() - start["first_seen_step"].keys())
        results[-1]["state_delta"] = state_view(data, state, c, new_refs)
        history = messages + [msg] + tool_messages(calls, results)
        next_tools, _ = request_tools(data, state, c, schemas)
        next_payload = sample_payload(c, state, next_tools, history, repeat=repeat)
        room = limit - counter(history, next_tools, payload=next_payload)
        if room >= 0:
            state["context_tokens_available"] = room
            results[-1]["state_delta"]["remaining"]["context_tokens_available"] = room
            state["messages"] = history
            retrieval.rankings.clear()
            return state, results
        if not delivered:
            only = prediction_only(schemas)
            next_payload = sample_payload(c, state, only, history, repeat=repeat)
            room = limit - counter(history, only, payload=next_payload)
            if room < 0:
                retrieval.rankings.clear()
                return None, results
            state["force_submit_next"] = True
            state["context_tokens_available"] = room
            results[-1]["state_delta"] = state_view(data, state, c, new_refs)
            state["messages"] = history
            retrieval.rankings.clear()
            return state, results
        key, count = delivered[-1]
        caps[key] = count - 1


class TokenCounter:
    def __init__(self, c):
        self.enable_thinking = c.get("AGENT_ENABLE_THINKING") == "true"
        self.lock = Lock()
        self.exact = bool(c.get("AGENT_TOKENIZER_PATH")) or not c.get("_remote")
        if not self.exact:
            self.identity = digest({"method": "utf8-envelope-estimate-v2"})
            return
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(config_path(c, "AGENT_TOKENIZER_PATH")), local_files_only=True
        )
        if c.get("AGENT_CHAT_TEMPLATE_FILE"):
            self.tokenizer.chat_template = config_path(c, "AGENT_CHAT_TEMPLATE_FILE").read_text()
        model_dir = config_path(c, "AGENT_TOKENIZER_PATH")
        hashes = {
            name: file_hash(model_dir / name)
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.json",
                "merges.txt",
            )
            if (model_dir / name).exists()
        }
        self.identity = digest(
            {
                "template": self.tokenizer.chat_template,
                "revision": c["AGENT_MODEL_REVISION"],
                "tokenizer_files": hashes,
            }
        )

    def __call__(self, messages, tools, *, payload=None):
        if not self.exact:
            envelope = payload if payload is not None else {"messages": messages, "tools": tools}
            return len(ordered_json(envelope).encode("utf-8"))
        with self.lock:
            return len(
                self.tokenizer.apply_chat_template(
                    messages,
                    tools=tools,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            )


def agent_payload(c, messages, tools, *, generation=0, seed=None, probe=False, namespace=None):
    remote = c.get("AGENT_MODEL_MODE", "local") == "api"
    payload = {
        "model": c["AGENT_LLM_MODEL"],
        "messages": messages,
        "tools": tools,
        "tool_choice": AGENT_TOOL_CHOICE,
        "stream": False,
        "max_tokens": integer(c, "AGENT_MAX_OUTPUT_TOKENS", 2048, 1),
        "temperature": (
            0 if probe else float(c["AGENT_REGENERATE_TEMPERATURE"] if generation else c["AGENT_TEMPERATURE"])
        ),
        **AGENT_THINKING,
    }
    if not remote:
        payload.update(thinking_params({**c, "AGENT_ENABLE_THINKING": "false"}, "AGENT"))
        payload["parallel_tool_calls"] = True
        if seed is not None:
            payload["seed"] = seed
    if namespace is not None:
        payload["user_id"] = namespace
    if probe:
        payload["max_tokens"] = min(payload["max_tokens"], 512)
    return payload


def verify_tool_capability(store, c, classes, schemas, counter):
    from experiment_io import verify_deployment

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


def prediction_only(schemas):
    return [tool for tool in schemas if tool["function"]["name"] == "predict"]


def request_seed(c, repeat, target, step, generation):
    return int(digest([integer(c, "AGENT_SEED", 234), repeat, target, step, generation])[:8], 16) % 2147483647


def sample_payload(c, state, schemas, messages, *, generation=0, repeat=0, decision=False):
    step = state["counts"]["model_rounds"] if decision else state["counts"]["model_rounds"] + 1
    return agent_payload(
        c, messages, schemas, generation=generation,
        seed=request_seed(c, repeat, state["target_id"], step, generation),
        namespace=c.get("_cache_namespaces", {}).get(state["mode"]),
    )


def retry_prompt(code):
    if code in ("INVALID_SEARCH", "REPEATED_INVALID_ACTION"):
        return SEARCH_RETRY_PROMPT
    if code in ("INVALID_PREDICTION", "CONFLICTING_PREDICTIONS"):
        return PREDICTION_RETRY_PROMPT
    return RETRY_PROMPT


def invalid_signature(calls, results):
    """Only consecutive identical, nonstructural failures without executed queries form a loop."""
    errors = []
    for call, result in zip(calls, results, strict=True):
        rows = result.get("by_source", [])
        for query_args, row in zip(call.get("queries", []), rows, strict=True):
            if row["executed"] or row["status"] in ("exhausted", "context_limited", "empty", "partial", "ok"):
                return None
            if "_pair_error" in query_args:
                return None
            errors.append([call["name"], row["source"], query_args.get("k"), row["status"]])
    return ordered_json(errors) if errors else None


def handle_round(store, key, task, data, c, classes, schemas, counter, *, retrieval=None):
    started = time.monotonic()
    if task.get("active") is None:
        start = copy.deepcopy(task["state"])
        start["counts"]["model_rounds"] += 1
        task["active"] = {"start": start, "generation": 0, "step": start["counts"]["model_rounds"]}
        store.save_task(key, task)
    active = task["active"]
    start = active["start"]
    step, generation = active["step"], active["generation"]
    tools, _ = request_tools(data, start, c, schemas, decision=True)
    messages = list(start["messages"])
    if generation:
        messages.append({"role": "user", "content": active.get("retry_prompt", RETRY_PROMPT)})

    def payload_for(tools):
        return sample_payload(c, start, tools, messages, generation=generation,
                              repeat=task["repeat_id"], decision=True)

    payload = payload_for(tools)
    limit = context_input_limit(c)
    if counter(messages, tools, payload=payload) > limit:
        tools = prediction_only(schemas)
        payload = payload_for(tools)
        if counter(messages, tools, payload=payload) > limit:
            task.update(status="context_failure", failure_code="INPUT_TOO_LARGE", state=start, active=None)
            task["elapsed_seconds"] = task.get("elapsed_seconds", 0) + time.monotonic() - started
            store.commit_step(key, task, {
                "step_id": step, "generation_index": generation, "event_status": "context_failure",
                "code": "INPUT_TOO_LARGE", "calls": [], "results": [],
                "remaining_before": remaining(start, c), "remaining_after": remaining(start, c),
            })
            return
        capacity_predict = True
    else:
        capacity_predict = False
    names = [tool["function"]["name"] for tool in tools]
    runtime = {**c, "_sample_recovery": max(0, task.get("sample_runs", 1) - 1)}
    raw, aid = request_model(store, runtime, "AGENT", key, step, generation, payload)
    calls = []
    diagnostics = {}
    try:
        message, calls = tool_response(raw, start["messages"])
        if any(call["name"] not in names for call in calls):
            raise CallError("UNDISCLOSED_TOOL", "Called a tool not disclosed this round.")
        predictions = [call for call in calls if call["name"] == "predict"]
        predicted = [validate_prediction(arguments(call), classes) for call in predictions]
        if len(set(predicted)) > 1:
            raise CallError("CONFLICTING_PREDICTIONS", "Conflicting predictions.")
        structural = 0
        for call in calls:
            if call["name"] in ("search_neighbors", "expand_community"):
                prepare_search(call)
                structural += call["structural_count"]
        if not predictions and not structural:
            raise CallError("INVALID_SEARCH", "No structurally valid search pair.")
        if not predictions:
            state, results = pack_tool_batch(
                data, start, message, calls, c, counter, schemas, repeat=task["repeat_id"],
                retrieval=retrieval, diagnostics=diagnostics,
            )
            signature = invalid_signature(calls, results) if state is not None else None
            if signature and signature == start.get("last_invalid_signature"):
                raise CallError("REPEATED_INVALID_ACTION", "Repeated invalid search without progress.")
            if state is not None:
                state["last_invalid_signature"] = signature
    except RetrievalError as error:
        # Discard the in-progress tool batch without rejecting the model request.
        for trace in diagnostics.values():
            if trace["status"] in ("ok", "partial", "empty"):
                trace["status"] = "rolled_back"
            trace.update(returned=[], returned_count=0, new_count=0)
        task.update(status="data_failure", failure_code=error.code, prediction=None,
                    state=start, active=None)
        task["elapsed_seconds"] = task.get("elapsed_seconds", 0) + time.monotonic() - started
        store.commit_step(key, task, {
            "step_id": step, "generation_index": generation, "event_status": "retrieval_failure",
            "code": error.code, "attempt_id": aid, "calls": calls, "results": [],
            "retrieval": list(diagnostics.values()),
            "remaining_before": remaining(start, c), "remaining_after": remaining(start, c),
        }, failure={
            "owner": key, "step_id": step, "generation_index": generation,
            "attempt_id": aid, "code": error.code, "message": str(error), "exposed": False,
        })
        return
    except CallError as error:
        task["elapsed_seconds"] = task.get("elapsed_seconds", 0) + time.monotonic() - started
        failure = {
            "owner": key, "step_id": step, "generation_index": generation,
            "attempt_id": aid, "code": error.code, "message": str(error), "exposed": False,
        }
        event = None
        failure["calls"] = calls
        if generation and error.code == "REPEATED_INVALID_ACTION":
            consumed = store.db.execute(
                "SELECT count(DISTINCT step || ':' || generation) FROM requests WHERE owner=? AND status <> 'prepared'",
                (key,),
            ).fetchone()[0]
            can_predict = (
                remaining(start, c)["model_rounds"] > 0
                and consumed < integer(c, "AGENT_MAX_MODEL_ROUNDS", 14, 1)
            )
            if can_predict:
                start = copy.deepcopy(start)
                start["force_submit_next"] = True
                start["forced_prediction_reason"] = "repeated_invalid_action"
                start["last_invalid_signature"] = None
                task.update(state=start, active=None)
                event = {
                    "step_id": step, "generation_index": generation, "event_status": "repeat_error_predict_only",
                    "code": error.code, "attempt_id": aid, "calls": calls, "results": [],
                    "retrieval": list(diagnostics.values()),
                    "remaining_before": remaining(active["start"], c), "remaining_after": remaining(start, c),
                }
                store.commit_step(key, task, event, rejection=(aid, failure))
                return
        if generation:
            task.update(status="protocol_failure", failure_code=error.code, prediction=None,
                        state=start, active=None)
            event = {
                "step_id": step, "generation_index": generation, "event_status": "invalid_call",
                "code": error.code, "attempt_id": aid, "calls": calls, "results": [],
                "retrieval": list(diagnostics.values()),
                "remaining_before": remaining(start, c), "remaining_after": remaining(start, c),
            }
        else:
            active["generation"] = 1
            active["retry_prompt"] = retry_prompt(error.code)
        store.commit_step(key, task, event, rejection=(aid, failure))
        return

    if predictions:
        state = copy.deepcopy(start)
        selected = predictions[0]
        results = [
            {"accepted": True} if call is selected else {"status": "skipped_after_predict"}
            for call in calls
        ]
        state["messages"] = start["messages"] + [assistant_message(message, calls)] + tool_messages(calls, results)
        rem = remaining(start, c)
        if start.get("forced_prediction_reason"):
            trigger = start["forced_prediction_reason"]
        elif capacity_predict or start.get("force_submit_next"):
            trigger = "context_replan"
        elif names != ["predict"]:
            trigger = "model"
        elif not rem["model_rounds"]:
            trigger = "round_limit"
        elif not rem["graph_tool_calls"]:
            trigger = "graph_budget"
        else:
            trigger = "no_available_query"
        task.update(status="submitted", prediction=predicted[0], reason=selected["reason"],
                    submit_trigger=trigger,
                    submit_after_failed_tool_round=start.get("last_event_status") == "tool_failed")
        event_status = "submitted"
    else:
        if state is None:
            state = copy.deepcopy(start)
            state["force_submit_next"] = True
            for call, result in zip(calls, results, strict=True):
                clean = result_shell(call)
                clean.update(status="context_limited", budget=remaining(start, c)["graph_tool_calls"])
                result.clear()
                result.update(clean)
            event_status = "context_replan"
        else:
            rows = [row for result in results for row in result["by_source"]]
            ok = sum(row["status"] in ("ok", "empty", "exhausted") for row in rows)
            failed = len(rows) - ok + sum(result["error"] is not None for result in results)
            partial = any(row["status"] == "partial" for row in rows)
            event_status = (
                "tool_partial" if partial or (ok and failed) else "tool_failed" if failed else "tool_ok"
            )
            state["counts"][event_status + "_rounds"] += 1
            state["counts"]["rounds_with_new_evidence"] += any(r["new_evidence"] for r in results)
    state["status"] = task["status"]
    state["last_event_status"] = event_status
    if step == 1:
        actions = []
        for call in calls:
            name = call["name"]
            if name == "search_neighbors":
                queries = call.get("queries")
                for item in queries if isinstance(queries, list) else []:
                    center = item.get("center") if isinstance(item, dict) else None
                    level = center[:2] if isinstance(center, str) else ""
                    actions.append({"F:": "fine_neighbors", "C:": "coarse_neighbors"}.get(level, name))
                if not queries:
                    actions.append(name)
            else:
                actions.append(name)
        state["first_action"] = "predict" if predictions else "+".join(dict.fromkeys(actions))
    task.update(state=state, active=None)
    task["elapsed_seconds"] = task.get("elapsed_seconds", 0) + time.monotonic() - started
    store.commit_step(key, task, {
        "step_id": step, "generation_index": generation, "accepted_attempt_id": aid,
        "event_status": event_status, "calls": calls, "results": results,
        "retrieval": list(diagnostics.values()),
        "duplicate_predictions": max(0, len(predictions) - 1),
        "new_evidence_count": sum(len(r.get("new_evidence", [])) for r in results),
        "remaining_before": remaining(start, c), "remaining_after": remaining(state, c),
        "submit_trigger": task.get("submit_trigger"),
    })


def temporary_io(error):
    if isinstance(error, sqlite3.OperationalError):
        code = getattr(error, "sqlite_errorcode", None)
        return code is not None and code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_IOERR)
    return isinstance(error, OSError) and error.errno in (errno.EAGAIN, errno.EBUSY, errno.EINTR, errno.ETIMEDOUT)


def run_sample_turns(store, key, data, c, classes, tools, counter, *, retrieval=None):
    retrieval = retrieval or Retrieval(data, RetrievalSettings.from_config(c))
    task = store.task(key)
    task.pop("next_retry_at", None)
    task["status"] = "running"
    task["sample_runs"] = task.get("sample_runs", 0) + 1
    store.save_task(key, task)
    turn_started = time.monotonic()
    try:
        while task["status"] == "running":
            turn_started = time.monotonic()
            handle_round(store, key, task, data, c, classes, tools, counter, retrieval=retrieval)
        return task["status"], None
    except Exception as error:
        # In-memory state can be ahead of the last successful SQLite commit.
        task = store.task(key)
        if task["status"] == "submitted":
            return "submitted", None
        if isinstance(error, RetryLater) or temporary_io(error):
            status = "retry_pending"
            task["next_retry_at"] = time.time() + integer(c, "RETRY_COOLDOWN_SECONDS", 60)
            code = "TEMPORARY_API" if isinstance(error, RetryLater) else "LOCAL_IO"
        elif isinstance(error, ContextFailure):
            status, code = "context_failure", "CONTEXT_TOO_LARGE"
        elif isinstance(error, ConfigFailure):
            status, code = "config_failure", "CONFIG_FAILURE"
        else:
            status, code = "data_failure", "LOCAL_DATA_OR_IMPLEMENTATION_FAILURE"
        from experiment_io import redact

        task.update(status=status, prediction=None, failure_code=redact(str(error)))
        task["elapsed_seconds"] = task.get("elapsed_seconds", 0) + time.monotonic() - turn_started
        store.save_task(key, task)
        store.failure(
            owner=key,
            code=code,
            message=str(error),
            traceback=traceback.format_exc(),
            exposed=False,
        )
        return status, task.get("next_retry_at")


def run_tasks(store, plan, data, c, classes, schemas, counter):
    workers = worker_count(c, "AGENT")
    retry_limit = integer(c, "MAX_RECOVERY_CYCLES_PER_LAUNCH", 3, 1)
    eligible = {"pending", "running", "retry_pending", "config_failure"}
    statuses = store.task_statuses()
    queue = {key: 0.0 for key in plan if statuses[key] in eligible}
    cycles = {}
    retrieval_settings = RetrievalSettings.from_config(c)
    ppr_cache = PPRCache(data) if retrieval_settings.mode == "target_ppr" else None
    for key in queue:
        if statuses[key] == "retry_pending":
            queue[key] = store.task(key).get("next_retry_at", 0)

    def work(key):
        connection = Store(store.path, initialize=False)
        with closing(connection.db):
            mode = connection.task(key)["mode"]
            retrieval = Retrieval(data, retrieval_settings, ppr_cache)
            return key, *run_sample_turns(
                connection, key, data, c, classes, schemas[mode], counter, retrieval=retrieval,
            )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        while queue:
            now = time.time()
            ready = [key for key, timestamp in queue.items() if timestamp <= now]
            if not ready:
                time.sleep(max(0, min(5, min(queue.values()) - now)))
                continue
            for key in ready:
                del queue[key]
            stop_dispatch = False

            def pending():
                for key in ready:
                    if stop_dispatch:
                        break
                    yield key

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
    root = str(Path(__file__).resolve().parent)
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
    with process_lock(folder):
        store = Store(folder / "experiment.sqlite")
        store.pin("config", fingerprint)
        store.pin("agent_protocol", AGENT_ALGORITHM)
        store.pin("cache_isolation", isolation)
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
            "normalization": NORMALIZATION_VERSION,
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
            if capability_only:
                store.export(folder / "exports")
                print("CAPABILITY_FINISHED", folder, flush=True)
                return 0
            dispatch_started = time.monotonic()
            try:
                run_tasks(store, plan, data, runtime, classes, schemas, counter)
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
        return 2 if incomplete else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="experiment.env")
    parser.add_argument("--target-split", choices=TARGET_SPLITS)
    parser.add_argument("--target-limit", type=int)
    parser.add_argument("--target-seed", type=int)
    parser.add_argument("--target-plan", help="Use an existing evaluation node plan")
    parser.add_argument("--experiment-id")
    parser.add_argument("--capability-only", action="store_true",
                        help="Verify the selected tool schema without running classification tasks")
    args = parser.parse_args()
    try:
        public = load_env(args.env)
        agent_modes(public)
        RetrievalSettings.from_config(public)
    except ConfigFailure as error:
        parser.error(str(error))
    c = load_env(args.env, model_stage="AGENT")
    if args.experiment_id:
        c["EXPERIMENT_ID"] = args.experiment_id
    if args.target_plan:
        c["AGENT_TARGET_PLAN"] = args.target_plan
    if c.get("AGENT_TARGET_PLAN") and any(
        value is not None for value in (args.target_split, args.target_limit, args.target_seed)
    ):
        parser.error("A target plan cannot be combined with explicit split, limit, or seed flags")
    for name in ("split", "limit", "seed"):
        value = getattr(args, "target_" + name)
        if value is not None:
            c["AGENT_TARGET_" + name.upper()] = str(value)
    for cycle in range(integer(c, "MAX_RECOVERY_CYCLES_PER_LAUNCH", 3, 1)):
        try:
            raise SystemExit(run(c, capability_only=args.capability_only))
        except RetryLater:
            if cycle + 1 < integer(c, "MAX_RECOVERY_CYCLES_PER_LAUNCH", 3, 1):
                time.sleep(integer(c, "RETRY_COOLDOWN_SECONDS", 60))
        except StageBusy as error:
            raise SystemExit(str(error)) from None
        except ConfigFailure as error:
            raise SystemExit(str(error)) from None
    raise SystemExit(2)


if __name__ == "__main__":
    main()
