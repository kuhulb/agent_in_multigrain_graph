"""V4.1 protocol and finite recovery acceptance, all HTTP responses simulated."""
import copy
import json
import os
from pathlib import Path

import httpx
import pytest

import multigrain.agent.context as agent_context
import multigrain.agent.loop as agent_loop
import multigrain.agent.prompts as agent_prompts
import multigrain.agent.protocol as agent_protocol
import test_experiment as baseline
from multigrain.infra.storage import Store, result_for_task
from multigrain.infra.usage import usage_for
from multigrain.version import AGENT_ALGORITHM
from test_experiment import CLASSES, call, names, native_response, one_token, pack, refs, sample

config = baseline.config
data = baseline.data


@pytest.mark.parametrize("args,expected", [
    ({"search": [["C:12", 8], ["C:8", 3]]}, [["C:12", 8], ["C:8", 3]]),
    ({"search": ["C:12", 3]}, [["C:12", 3]]),
    ({"node": "C:12", "k": 3}, [["C:12", 3]]),
    ({"center": "C:12", "k": 3}, [["C:12", 3]]),
    ({"community": "C:12", "k": 3}, [["C:12", 3]]),
    ({"queries": [{"center": "C:12", "k": 3}, {"community": "C:8", "k": 2}]},
     [["C:12", 3], ["C:8", 2]]),
    ({"search": [{"node": "C:12", "k": 3}]}, [["C:12", 3]]),
    ({"search": [["c:8", 3]]}, [["C:8", 3]]),
    ({"center": "c:12", "community": "C:12", "node": "C:12", "k": 3}, [["C:12", 3]]),
    ({"search": [["C:12", 3]], "queries": [{"center": "c:12", "k": 3}],
      "node": "C:12", "k": 3}, [["C:12", 3]]),
    ({"search": [["f:0008", 3]]}, [["F:0008", 3]]),
])
@pytest.mark.parametrize("tool", ["search_neighbors", "expand_community"])
def test_unambiguous_normalization(args, expected, tool):
    original = copy.deepcopy(args)
    args = dict(args, reason={"original": "nonstring reason"})
    result = agent_protocol.normalize_search(args, tool)
    assert result["normalized_arguments"] == {"search": expected, "reason": {"original": "nonstring reason"}}
    field = "community" if tool == "expand_community" else "center"
    assert result["queries"] == [{field: node, "k": k} for node, k in expected]
    assert result["structural_count"] == len(expected)
    assert original == {k: v for k, v in args.items() if k != "reason"}


@pytest.mark.parametrize("args", [
    {}, {"reason": "x"}, {"search": []}, {"search": None}, {"queries": "bad"},
    {"search": [["C:0", 1]], "center": "C:1", "k": 1},
    {"search": [["C:0", 1]], "queries": [{"node": "C:0", "k": 2}]},
    {"search": [["C:0", True]], "queries": [{"node": "C:0", "k": 1}]},
    {"search": [["C:0", 1]], "unrecognized_operation": "expand"},
    {"node": "C:0"}, {"node": "C:0", "center": "C:1", "k": 1},
    {"search": [["C:0", 1]], "queries": [["C:0"]]},
])
def test_ambiguous_or_missing_root_intent_is_fatal(args):
    with pytest.raises(agent_protocol.CallError) as error:
        agent_protocol.normalize_search(args, "search_neighbors")
    assert error.value.code == "INVALID_SEARCH"


@pytest.mark.parametrize("raw", [
    '{"search":[["C:0",1]],"search":[["C:1",1]]}',
    '{"search":[{"center":"C:0","center":"C:1","k":1}]}',
    '{"prediction":"a","prediction":"b"}',
    '{"search":[["F:0",NaN]]}',
    "{'search': [('F:0', 1)]}",
    '{"search":[["F:0",1]]',
])
def test_no_duplicate_key_guessing_or_pseudo_json(raw):
    with pytest.raises(agent_protocol.CallError, match="valid JSON"):
        agent_protocol.arguments({"arguments": raw})


def test_equal_duplicate_json_keys_and_invalid_node_spelling():
    assert agent_protocol.arguments({"arguments": '{"search":[["F:0",1]],"search":[["F:0",1]]}'}) == {"search": [["F:0", 1]]}
    item = agent_protocol.normalize_search({"search": [["f:00", 1]]}, "search_neighbors")
    assert item["queries"][0]["center"] == "F:00"


@pytest.mark.parametrize("bad", [
    [], ["F:0"], ["F:0", 1, 2], {"k": 1}, {"node": "F:0"},
    {"node": "F:0", "center": "C:0", "k": 1}, [42, 1], {"node": "F:0", "k": 1, "extra": True},
])
def test_partial_pairs_do_not_remove_legal_queries(data, config, bad):
    data["coarse_adj"][0] = {}
    final, results = pack(data, config, [call("search_neighbors", {
        "search": [["F:0", 1], bad], "reason": "Get related evidence.",
    })])
    rows = results[0]["by_source"]
    assert rows[0]["executed"] and refs(rows[0]) == ["F:1"]
    assert rows[1]["status"] == "invalid_args" and not rows[1]["executed"]
    assert final["counts"]["graph_tool_calls"] == 1
    assert "Invalid search pair. Expected [node ID, k]." in final["messages"][-1]["content"]


@pytest.mark.parametrize("k", [True, False, 1.0, "1", 0, -1, 11, None])
def test_k_is_never_coerced_clamped_or_defaulted(data, config, k):
    final, results = pack(data, config, [call("search_neighbors", {
        "search": [["F:0", k], ["C:0", 1]],
    })])
    assert [r["status"] for r in results[0]["by_source"]] == ["invalid_args", "ok"]
    assert final["counts"]["graph_tool_calls"] == 1


@pytest.mark.parametrize("mode", ["fine_only", "coarse_only", "multi"])
def test_v40_legal_queries_match_v41_exact_execution(data, config, mode):
    node = "F:0" if mode == "fine_only" else "C:0"
    first = agent_context.make_sample_state(data, 0, mode, CLASSES, config)
    first["counts"]["model_rounds"] = 1
    old_state, old = pack(data, config, [call("search_neighbors", {"queries": [{"center": node, "k": 2}]})], first)
    new_state, new = pack(data, config, [call("search_neighbors", {"search": [[node, 2]]})], first)
    assert old == new
    for state in (old_state, new_state):
        native = state["messages"][-2]["tool_calls"][0]["function"]
        native["arguments"] = json.loads(native["arguments"])
    assert old_state == new_state


@pytest.mark.parametrize("variant", ["prefix_items", "simplified"])
@pytest.mark.parametrize("mode", ["fine_only", "coarse_only", "multi"])
def test_schema_variant_and_field_order_are_global(config, variant, mode):
    config["AGENT_SEARCH_SCHEMA_VARIANT"] = variant
    tools = agent_protocol.tool_schemas(CLASSES, config, mode=mode)
    for tool in tools:
        props = tool["function"]["parameters"]["properties"]
        required = tool["function"]["parameters"]["required"]
        assert list(props) == required == (["prediction", "reason"] if tool["function"]["name"] == "predict" else ["search", "reason"])
        if "search" in props:
            outer = props["search"]
            assert outer["maxItems"] == 4 and outer["minItems"] == 1
            pair = outer["items"]
            assert pair["minItems"] == pair["maxItems"] == 2
            if variant == "prefix_items":
                assert pair["prefixItems"] == [{"type": "string"}, {"type": "integer", "minimum": 1, "maximum": 10}]
                assert pair["items"] is False
            else:
                assert pair["items"] == {} and "prefixItems" not in pair
                assert outer["description"].endswith("k must be an integer from 1 to 10.")
    if mode != "multi":
        assert "expand_community" not in names(tools)
    description = tools[0]["function"]["description"]
    assert ("Query an F: node to retrieve its 1-hop fine-grained neighbors in the original graph."
            in description) == (mode != "coarse_only")
    assert ("Query a C: node to retrieve its 1-hop coarse-grained neighbors in the coarse graph."
            in description) == (mode != "fine_only")
    if mode == "multi":
        assert '[["F:125", 3]] retrieves fine-grained neighbors.' in description
        assert '[["C:12", 3]] retrieves coarse-grained neighbors.' in description
    neighbor_search = tools[0]["function"]["parameters"]["properties"]["search"]
    assert "Choose k according to the evidence needed and node degree." in neighbor_search["description"]
    assert "starting point" not in neighbor_search["description"]
    text = json.dumps(tools)
    assert not any(f'"{name}"' in text for name in ("queries", "center", "community", "node"))
    if mode == "fine_only":
        assert "coarse-grained" not in text and "C:" not in text
    if mode == "coarse_only":
        assert "fine-grained" not in text and "F:" not in text


def synthetic_run(data, config, tmp_path, monkeypatch, decisions, mode="multi", task_key="t"):
    received = []
    index = iter(decisions)

    def post(url, **kwargs):
        received.append(copy.deepcopy(kwargs["json"]))
        return httpx.Response(200, json=next(index))

    monkeypatch.setattr(httpx, "post", post)
    config.update(AGENT_LLM_BASE_URL="http://localhost/v1", AGENT_MAX_HTTP_ATTEMPTS="1")
    store = Store(tmp_path / "v41.sqlite")
    store.pin("agent_protocol", AGENT_ALGORITHM)
    task = sample(data, config, mode)
    schemas = agent_protocol.tool_schemas(CLASSES, config, mode=mode)
    return store, task, schemas, received


@pytest.mark.parametrize("args", [
    {"center": "f:0", "k": 1, "reason": "  preserve reason  "},
    {"search": ["F:0", 1], "reason": "  preserve reason  "},
    {"queries": [{"community": "F:0", "k": 1}], "reason": "  preserve reason  "},
])
def test_compatibility_rewrites_only_new_valid_history(data, config, tmp_path, monkeypatch, args):
    first = native_response([call("search_neighbors", args, id="s")], content="Preserve the full ordinary text.")
    final = native_response([call("predict", {"prediction": "a", "reason": "Sufficient."}, id="p")])
    store, task, schemas, received = synthetic_run(data, config, tmp_path, monkeypatch, [first, final], mode="fine_only")
    for _ in range(2):
        agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
    assert task["status"] == "submitted" and task["state"]["counts"]["graph_tool_calls"] == 1
    assistant = received[1]["messages"][2]
    assert assistant["content"] == "Preserve the full ordinary text."
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {
        "search": [["F:0", 1]], "reason": "  preserve reason  ",
    }
    assert json.loads(store.db.execute("SELECT response FROM requests WHERE step=1").fetchone()[0]) == first
    event = json.loads(store.db.execute("SELECT data FROM events WHERE key='t:1'").fetchone()[0])
    c, = event["calls"]
    assert c["raw_arguments"] == first["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert c["normalized_arguments"] == json.loads(assistant["tool_calls"][0]["function"]["arguments"])
    assert c["normalization_types"] and not c["standard_protocol"]
    stats = result_for_task(store.db, "t", task)["protocol_statistics"]
    assert stats["accepted_compatible_search_calls"] == 1 and stats["semantic_query_errors"] == 0
    destination = os.environ.get("V41_ACCEPTANCE_OUTPUT")
    if destination:
        p = Path(destination)
        p.mkdir(parents=True, exist_ok=True)
        (p / "simulated_compatibility.json").write_text(json.dumps({
            "source": "offline simulated HTTP",
            "raw_response": first, "committed_call": c, "actual_followup_request": received[1],
        }, indent=2), encoding="utf-8")


@pytest.mark.parametrize("args", [
    {}, {"search": []}, {"search": [["F:0"]]}, {"search": [[123, 1]]},
    {"search": [["F:0", 1]], "node": "F:1", "k": 1},
])
def test_missing_search_intent_rolls_back_with_specific_temporary_prompt(data, config, tmp_path, monkeypatch, args):
    decisions = [
        native_response([call("search_neighbors", args, id="bad")]),
        native_response([call("predict", {"prediction": "a", "reason": "Use existing evidence."}, id="p")]),
    ]
    store, task, schemas, received = synthetic_run(data, config, tmp_path, monkeypatch, decisions)
    original = copy.deepcopy(task["state"])
    agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
    assert task["active"]["generation"] == 1
    assert task["state"] == original
    agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
    assert received[1]["messages"] == original["messages"] + [{"role": "user", "content": agent_prompts.SEARCH_RETRY_PROMPT}]
    assert task["state"]["messages"][:2] == original["messages"]
    assert task["state"]["messages"][2]["tool_calls"][0]["id"] == "p"
    assert usage_for(store.db, "t")["total_tokens"] == 30


@pytest.mark.parametrize("broken", [
    '{"search":[["F:0",1]]',
    '{"search":[["F:0",1]],"center":"C:0","k":1}',
])
def test_invalid_search_alongside_predict_still_rolls_back(data, config, tmp_path, monkeypatch, broken):
    raw = native_response([
        dict(call("search_neighbors", {}, id="s"), arguments=broken),
        call("predict", {"prediction": "a"}, id="p"),
    ])
    store, task, schemas, received = synthetic_run(data, config, tmp_path, monkeypatch, [raw])
    agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
    assert task["status"] == "running" and task["active"]["generation"] == 1
    assert task.get("prediction") is None and task["state"]["counts"]["graph_tool_calls"] == 0


@pytest.mark.parametrize("successful_repair", [False, True])
def test_repeated_semantic_error_uses_one_repair_then_forces_prediction(
    data, config, tmp_path, monkeypatch, successful_repair
):
    bad = lambda ident: native_response([call("search_neighbors", {"search": [["F:5", 1]], "reason": "Try a source."}, id=ident)])
    repaired = native_response([call("search_neighbors", {"search": [["F:0", 1]], "reason": "Use the visible source."}, id="repair")])
    final = native_response([call("predict", {"prediction": "a", "reason": "Existing evidence suffices."}, id="p")])
    responses = [bad("first"), bad("second"), repaired if successful_repair else bad("third"), final]
    store, task, schemas, received = synthetic_run(data, config, tmp_path, monkeypatch, responses, mode="fine_only")
    for index in range(4):
        agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
        # Exercise persisted active/start recovery after every attempt.
        task = store.task("t")
        if index == 1:
            assert task["active"]["generation"] == 1 and task["state"]["counts"]["model_rounds"] == 1
    assert task["status"] == "submitted" and task["state"]["counts"]["model_rounds"] == 3
    assert task["state"]["counts"]["graph_tool_calls"] == int(successful_repair)
    assert received[2]["messages"] == received[1]["messages"] + [{"role": "user", "content": agent_prompts.SEARCH_RETRY_PROMPT}]
    if not successful_repair:
        assert names(received[3]["tools"]) == ["predict"]
        assert task["submit_trigger"] == "repeated_invalid_action"
        assert "third" not in json.dumps(task["state"]["messages"]) and "second" not in json.dumps(task["state"]["messages"])
    else:
        assert task["submit_trigger"] == "model"
    assert not any(m.get("content") == agent_prompts.SEARCH_RETRY_PROMPT for m in task["state"]["messages"])
    assert usage_for(store.db, "t")["attempts"] == 4 and usage_for(store.db, "t")["total_tokens"] == 60
    dest = os.environ.get("V41_ACCEPTANCE_OUTPUT")
    if dest and not successful_repair:
        path = Path(dest)
        path.mkdir(parents=True, exist_ok=True)
        (path / "simulated_repeated_error.json").write_text(json.dumps({
            "source": "offline simulated HTTP", "requests": received,
            "events": [json.loads(row[0]) for row in store.db.execute("SELECT data FROM events")],
            "failures": [json.loads(row[0]) for row in store.db.execute("SELECT data FROM failures")],
            "final_task": task, "usage": usage_for(store.db, "t"),
        }, indent=2), encoding="utf-8")


def test_seen_only_relation_is_progress_and_never_a_repeated_error(data, config):
    data["coarse_adj"][0] = {}
    state = agent_context.make_sample_state(data, 0, "multi", CLASSES, config)
    state["seen_fine"].append(1)
    state["first_seen_step"]["F:1"] = 0
    state["counts"]["model_rounds"] = 1
    calls = [call("search_neighbors", {"search": [["F:0", 1]]})]
    next_state, results = pack(data, config, calls, state)
    assert agent_loop.invalid_signature(calls, results) is None
    assert results[0]["by_source"][0]["executed"] and not results[0]["new_evidence"]
    assert next_state["counts"]["graph_tool_calls"] == 1


def test_no_prediction_request_after_repetition_exhausts_request_allowance(data, config, tmp_path, monkeypatch):
    config["AGENT_MAX_MODEL_ROUNDS"] = "3"
    responses = [native_response([call("search_neighbors", {"search": [["F:5", 1]]}, id=f"bad{i}")]) for i in range(3)]
    store, task, schemas, received = synthetic_run(data, config, tmp_path, monkeypatch, responses, mode="fine_only")
    for _ in range(3):
        agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
    assert len(received) == 3 and task["status"] == "protocol_failure"


def test_flat_f1510_is_not_a_different_action_and_pair_errors_are_not_silent(data, config):
    payload = {"center": "F:1510", "k": 3, "reason": "Related neighbors may clarify the topic."}
    result = agent_protocol.normalize_search(payload, "search_neighbors")
    assert result["queries"] == [{"center": "F:1510", "k": 3}]
    assert result["normalized_arguments"]["search"] == [["F:1510", 3]]
    data["fine_adj"].extend([[] for _ in range(1511 - len(data["fine_adj"]))])
    data["fine_texts"].extend(["Synthetic node" for _ in range(1511 - len(data["fine_texts"]))])
    data["fine_adj"][1510] = [1]
    state = agent_context.make_sample_state(data, 0, "fine_only", CLASSES, config)
    state["seen_fine"].append(1510)
    state["first_seen_step"]["F:1510"] = 0
    state["counts"]["model_rounds"] = 1
    next_state, retrieved = pack(data, config, [call("search_neighbors", payload)], state)
    assert refs(retrieved[0]["by_source"][0]) == ["F:1"]
    assert retrieved[0]["by_source"][0]["executed"]
    assert next_state["counts"]["graph_tool_calls"] == 1
    call_value = call("expand_community", {"center": "C:1", "k": 2})
    multi, _ = pack(data, config, [call("search_neighbors", {"center": "C:0", "k": 1}, id="discover")])
    multi["counts"]["model_rounds"] += 1
    _, results = pack(data, config, [call_value], multi)
    assert refs(results[0]["by_source"][0]) == ["F:2", "F:3"]


def test_partial_compatibility_history_keeps_invalid_item_and_position(data, config):
    data["coarse_adj"][0] = {}
    malformed = {"node": "F:2"}  # k is absent, so no action is inferred for this item.
    calls = [call("search_neighbors", {"queries": [
        {"center": "F:0", "k": 1}, malformed,
    ], "reason": "  keep  "})]
    state, result = pack(data, config, calls)
    history = json.loads(state["messages"][-2]["tool_calls"][0]["function"]["arguments"])
    assert history == {"search": [["F:0", 1], malformed], "reason": "  keep  "}
    assert [row["status"] for row in result[0]["by_source"]] == ["ok", "invalid_args"]
