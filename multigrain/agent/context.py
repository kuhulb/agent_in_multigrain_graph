"""Multigrain agent context."""

from __future__ import annotations

from threading import Lock
import copy

from multigrain.agent.prompts import system_prompt
from multigrain.agent.protocol import (
    AGENT_THINKING,
    AGENT_TOOL_CHOICE,
    CallError,
    assistant_message,
    prepare_search,
    tool_schemas,
)
from multigrain.agent.state import (
    evidence,
    ref,
    remaining,
    request_tools,
    state_view,
)
from multigrain.agent.tools import query, result_shell, source_result, target_similarity
from multigrain.infra.config import config_path, integer
from multigrain.infra.files import digest, file_hash, ordered_json
from multigrain.infra.llm import thinking_params
from multigrain.retrieval.ppr import RetrievalError
from multigrain.retrieval.ranking import Retrieval
from multigrain.retrieval.settings import RetrievalSettings
from multigrain.version import AGENT_ALGORITHM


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
            "duplicate_source_queries": 0,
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
            f"Target coarse-grained node {community['ref']}", community["text"],
            degree=community["structure"]["degree"], members=community["structure"]["size"],
            similarity=community["similarity_to_target"],
        ))
    s["initial_evidence"] = {"target": target_evidence, "community": community}
    s["counts"]["initial_evidence_chars"] = len(target_evidence["text"]) + (
        len(community["text"]) if community else 0
    )
    budget = remaining(s, c)
    blocks.append(query_budget_text(budget["graph_tool_calls"], budget.get("fine_grained_queries")))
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


def node_text(header, text, *, degree=None, members=None, similarity=None, initial=True):
    fields = []
    if similarity is not None and not initial:
        fields.append(f"Similarity to target: {similarity:.3f}")
    if degree is not None:
        fields.append(f"Degree: {degree}")
    if members is not None:
        fields.append(f"Members: {members}")
    if similarity is not None and initial:
        fields.append(f"Similarity to target: {similarity:.3f}")
    body = ["  " + line for line in text.split("\n")]
    return "\n".join([header, *fields, "Text:", *body])


def query_budget_text(total, fine=None):
    text = f"Remaining source queries: {total}"
    if fine is not None:
        text += f"\nRemaining fine-grained queries: {fine}"
    return text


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
                    content += f"\nSimilarity to target: {item['semantic_score']:.3f}"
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
        if status == "empty":
            sections.append(f"No {plural}.")
        if status == "partial":
            sections.append("Partial results due to context capacity.")
        elif status == "context_limited":
            sections.append("Insufficient context capacity.")
        blocks.extend(sections)
    blocks.append(query_budget_text(result["budget"], result.get("fine_grained_budget")))
    return "\n\n".join(blocks)


def tool_messages(calls, results):
    return [
        {"role": "tool", "tool_call_id": call["id"], "content": render_tool_result(result)}
        for call, result in zip(calls, results, strict=True)
    ]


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
                    "execution_attempts": 0,
                })
                trace.update(returned=[], returned_count=0, new_count=0, seen_count=0, evidence_chars=0)
                try:
                    if "_pair_error" in args:
                        raise CallError("invalid_args", "Invalid search pair. Expected [node ID, k].")
                    if position > per_round:
                        raise CallError("round_limit", "Round query limit reached.")
                    row, new, known = query(
                        data, state, start, call, args, c, step, retrieval, trace, caps.get(key),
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
                if row["status"] in ("invalid_center", "invalid_args", "mode_forbidden", "initial_coarse_search_required"):
                    counts["invalid_queries"] += 1
                elif row["status"] == "duplicate_source_query":
                    counts["duplicate_queries"] += 1
                    counts["duplicate_source_queries"] += 1
                elif row["status"] in ("budget_exhausted", "fine_budget_exhausted", "round_limit", "context_limited"):
                    counts["skipped_queries"] += 1
                elif row["status"] == "empty":
                    counts["empty_queries"] += 1
            result["ok"] = any(r["executed"] for r in result["by_source"])
            results.append(result)
        budget = remaining(state, c)
        for result in results:
            result["budget"] = budget["graph_tool_calls"]
            if "fine_grained_queries" in budget:
                result["fine_grained_budget"] = budget["fine_grained_queries"]
            for row in result["by_source"]:
                if row["total_count"] is not None:
                    row["remaining"] = row["total_count"] if row["status"] == "context_limited" else 0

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
