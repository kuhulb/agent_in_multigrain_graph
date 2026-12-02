"""Multigrain agent protocol."""

from __future__ import annotations

import json
import re

from multigrain.agent.prompts import MODES
from multigrain.infra.config import integer
from multigrain.infra.errors import ConfigFailure
from multigrain.infra.files import ordered_json, reason_issue


AGENT_TOOL_CHOICE = "required"


AGENT_THINKING = {"thinking": {"type": "disabled"}}


NORMALIZATION_VERSION = "search-pairs-v1"


class CallError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def tool_schemas(classes, c=None, *, mode):
    c = c or {}
    if mode not in MODES:
        raise ValueError(f"Unknown Stage 2 mode: {mode}")
    subject, references = {
        "fine_only": ("fine-grained nodes", "fine-grained node IDs (F:)"),
        "coarse_only": ("coarse-grained nodes", "coarse-grained node IDs (C:)"),
        "multi": ("nodes", "fine-grained (F:) or coarse-grained (C:) node IDs"),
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

    description = (
        f"Retrieve 1-hop neighbors of previously seen {subject}, ranked by relevance to the target node. "
    )
    if mode in ("fine_only", "multi"):
        description += "Query an F: node to retrieve its 1-hop fine-grained neighbors in the original graph. "
    if mode in ("coarse_only", "multi"):
        description += "Query a C: node to retrieve its 1-hop coarse-grained neighbors in the coarse graph. "
    if mode == "multi":
        description += (
            'F: denotes a fine-grained node and C: denotes a coarse-grained node. '
            '[["F:125", 3]] retrieves fine-grained neighbors. '
            '[["C:12", 3]] retrieves coarse-grained neighbors. '
        )
    description += (
        "Previously seen nodes count toward k and are referenced by ID. Query each node only once with this tool."
    )
    tools = [schema(
        "search_neighbors", description, "search",
        search_schema(
            f"A list of [node ID, k] pairs. Use {references} seen before this round. "
            "Each pair retrieves up to k neighbors, including previously seen neighbors. Choose k "
            "according to the evidence needed and node degree."
        ),
        "Briefly explain what evidence is missing and why these searches may help.",
    )]
    if mode == "multi":
        tools.append(schema(
            "expand_community",
            "Expand previously observed coarse-grained nodes, excluding the target node's own community, "
            "to retrieve detailed member-level evidence from relevant regions. "
            "Previously seen nodes count toward k and are referenced by ID. "
            "Expand each community only once.",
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
