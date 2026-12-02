import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import multigrain.agent.context as agent_context
import multigrain.agent.loop as agent_loop
import multigrain.agent.prompts as agent_prompts
import multigrain.agent.protocol as agent_protocol
import multigrain.agent.state as agent_state
import multigrain.experiment.plan as experiment_plan
import multigrain.experiment.runner as experiment_runner
from multigrain.experiment import runner
from multigrain.infra import config as infra_config
from multigrain.graph.coarsening import make_coarse
from multigrain.graph.dataset import load_raw_graph
from multigrain.graph.embeddings import chunk_ranges
from multigrain.graph.summarization import summarize_pack
from multigrain.evaluation.evaluate import evaluate_rows
from multigrain.infra.files import write_jsonl
from multigrain.infra.llm import request_model
from multigrain.infra.storage import Store
from multigrain.infra.usage import usage_for


@pytest.fixture
def config():
    return {
        "AGENT_RETRIEVAL_MODE": "semantic",
        "AGENT_MAX_GRAPH_TOOL_CALLS": "6",
        "AGENT_MAX_MODEL_ROUNDS": "14",
        "AGENT_MAX_SEARCH_CALLS_PER_ROUND": "4",
        "AGENT_MIN_K": "1",
        "AGENT_MAX_K": "10",
        "AGENT_MAX_OUTPUT_TOKENS": "20",
        "AGENT_CONTEXT_SAFETY_TOKENS": "0",
        "AGENT_CONTEXT_WINDOW_TOKENS": "10000",
        "AGENT_LLM_MODEL": "test",
        "AGENT_TEMPERATURE": "0",
        "AGENT_REGENERATE_TEMPERATURE": ".2",
        "AGENT_SEED": "234",
        "AGENT_ENABLE_THINKING": "false",
        "AGENT_THINKING_CONTROL": "non_thinking_model",
    }


@pytest.fixture
def data():
    edges = [[0, 1], [1, 2], [1, 4], [2, 3], [3, 4], [4, 5]]
    adj = [[] for _ in range(6)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    raw = {
        "papers": [{"title": f"Title {i}", "abstract": f"Abstract {i}"} for i in range(6)],
        "paper_ids": [str(i) for i in range(6)],
        "fine_edges": edges,
        "fine_adj": adj,
        "graph_sha256": "test",
    }
    partition = {
        "communities": [
            {"members": group, "original_stats": {"level": "Core"}}
            for group in [[0, 1], [2, 3], [4, 5]]
        ],
        "source_sha256": "test",
        "weight_convention": "unit",
    }
    coarse = make_coarse(raw, partition, "toy")
    for row in coarse["communities"]:
        row.update(
            summary="summary " + str(row["id"]),
            keywords=[],
            summary_source="llm",
            support_fine_ids=[],
        )
    return {
        "raw": raw,
        "coarse": coarse,
        "fine_adj": adj,
        "coarse_adj": [{1: 1, 2: 1}, {0: 1, 2: 1}, {0: 1, 1: 1}],
        "members": [[0, 1], [2, 3], [4, 5]],
        "mapping": [0, 0, 1, 1, 2, 2],
        "fine_texts": [f"complete fine text {i}" for i in range(6)],
        "coarse_texts": [f"complete coarse text {i}" for i in range(3)],
        "vectors": {
            "fine": np.array(
                [[1.0, 0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.5, 0.5]]
            ),
            "coarse": np.array([[1.0, 0], [0.9, 0.1], [0.8, 0.2]]),
        },
    }


CLASSES = [{"class_id": "a", "name": "A"}, {"class_id": "b", "name": "B"}]


def test_stratified_plan_has_exact_size_coverage_and_fixed_order():
    from scripts.prepare_eval_plan import sample_targets

    rows = [
        {"paper_id": f"p{i}", "truth": "a" if i < 90 else "b", "split": "test"} for i in range(100)
    ]
    rows.extend({"paper_id": f"v{i}", "truth": "b", "split": "val"} for i in range(10))
    ids, counts, population = sample_targets(rows, "test", 20, 234)
    assert counts == {"a": 18, "b": 2} and population == 100
    assert len(set(ids)) == 20 and all(value.startswith("p") for value in ids)
    assert sample_targets(list(reversed(rows)), "test", 20, 234)[0] == ids
    assert sample_targets(rows, "test", 2, 234)[1] == {"a": 1, "b": 1}
    with pytest.raises(ValueError, match="Sample size"):
        sample_targets(rows, "test", 101, 234)


def test_fixed_plan_validation_and_resume(tmp_path):
    from multigrain.infra.files import write_json

    cache = tmp_path / "experiment"
    store = Store(cache / "experiment.sqlite")
    write_json(tmp_path / "classes.json", CLASSES)
    (tmp_path / "targets.tsv").write_text(
        "paper_id\tclass_id\tsplit\np0\ta\ttrain\np1\ta\ttest\np2\tb\ttest\n"
    )
    c = {
        "_base": str(tmp_path),
        "DATA_DIR": str(tmp_path),
        "DATASET": "toy",
        "AGENT_TARGET_PLAN": "plan.json",
    }
    raw = {"graph_sha256": "graph-v1", "paper_id_to_fine": {"p0": 0, "p1": 1, "p2": 2}}
    data = {"raw": raw, "coarse": {"dataset": "toy"}}
    _, rows, sources = experiment_plan.load_evaluation_labels(c, raw)
    plan = {
        "schema_version": 1,
        "dataset": "toy",
        "source_graph_sha256": "graph-v1",
        "label_source": sources,
        "split": "test",
        "size": 2,
        "seed": 234,
        "paper_ids": ["p2", "p1"],
    }
    with pytest.raises(ValueError, match="outside"):
        experiment_plan.select_plan_targets(
            dict(plan, paper_ids=["p1", "p0"]), rows, "toy", "graph-v1", sources
        )
    with pytest.raises(ValueError, match="label/split version"):
        experiment_plan.select_plan_targets(plan, rows, "toy", "graph-v1", {})
    train_plan = dict(plan, split="train", size=1, paper_ids=["p0"])
    assert experiment_plan.select_plan_targets(train_plan, rows, "toy", "graph-v1", sources) == [rows[0]]
    with pytest.raises(ValueError, match="outside"):
        experiment_plan.select_plan_targets(dict(train_plan, paper_ids=["p1"]), rows, "toy", "graph-v1", sources)
    write_json(tmp_path / "plan.json", plan)
    fixed = experiment_plan.freeze_inputs(c, data, cache, store)
    assert [row["fine_id"] for row in fixed["targets"]] == [2, 1]
    assert experiment_plan.freeze_inputs(c, data, cache, store) == fixed
    write_json(tmp_path / "plan.json", dict(plan, paper_ids=["p1", "p2"]))
    with pytest.raises(ValueError, match="Target plan changed"):
        experiment_plan.freeze_inputs(c, data, cache, store)


def call(name, args, id="call_1", index=0):
    return {"name": name, "arguments": json.dumps(args), "id": id, "index": index}


def search(center, k=1):
    return {"search": [[center, k]]}


def test_graph_ids_edges_and_labels_are_separate(tmp_path):
    write_jsonl(
        tmp_path / "papers.jsonl",
        [
            {"paper_id": "002", "title": "b", "abstract": ""},
            {"paper_id": "001", "title": "a", "abstract": ""},
            {"paper_id": "010", "title": "c", "abstract": ""},
        ],
    )
    (tmp_path / "citations.tsv").write_text("source_id\ttarget_id\n002\t001\n001\t002\n001\t001\n")
    raw = load_raw_graph(tmp_path)
    assert (
        raw["paper_ids"] == ["001", "002", "010"]
        and raw["fine_edges"] == [[0, 1]]
        and raw["fine_adj"][2] == []
    )
    assert "truth" not in raw


def test_packing_skips_truly_empty_original_text(data):
    data["raw"]["papers"][0] = {"title": "", "abstract": ""}
    packed, supports, _ = summarize_pack(data["raw"], [0, 1])
    assert supports == [1] and "[Node 0]" in packed


@pytest.mark.parametrize("length", [1, 8189, 8190, 8191, 16380, 30000])
def test_embedding_windows_cover_tail(length):
    blocks = list(chunk_ranges(length, 8190, 128))
    assert sum(x[2] for x in blocks) == length and blocks[-1][1] == length
    assert all(b - a + 2 <= 8192 for a, b, _ in blocks)


def one_token(*args, **kwargs):
    return 1


def pack(data, config, calls, state=None, counter=one_token):
    if state is None:
        state = agent_context.make_sample_state(data, 0, "multi", CLASSES, config)
        state["counts"]["model_rounds"] = 1
    schemas = agent_protocol.tool_schemas(CLASSES, config, mode=state["mode"])
    return agent_context.pack_tool_batch(data, state, {}, calls, config, counter, schemas)


def names(tools):
    return [tool["function"]["name"] for tool in tools]


def refs(row):
    return [entry["ref"] for entry in row["items"]]


def native_response(calls, **fields):
    return {"choices": [{"finish_reason": "tool_calls", "message": agent_protocol.assistant_message(fields, calls)}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3}}


def sample(data, config, mode="multi", *, rounds=0):
    state = agent_context.make_sample_state(data, 0, mode, CLASSES, config)
    state["counts"]["model_rounds"] = rounds
    return {"status": "running", "mode": mode, "target_id": 0, "repeat_id": 0, "state": state}


def test_fine_only_has_no_community_signal(data, config):
    state = agent_context.make_sample_state(data, 0, "fine_only", CLASSES, config)
    final, results = pack(data, config, [call("search_neighbors", search("C:999"))], state)
    assert results[0]["by_source"][0]["status"] == "mode_forbidden"
    assert final["seen_coarse"] == [] and final["counts"]["graph_tool_calls"] == 0
    assert final["messages"][-1]["content"] == (
        "Cannot search C:999 in this mode. Only fine-grained nodes (F:) can be searched.\n\n"
        "Remaining source queries: 6"
    )


@pytest.mark.parametrize("name,args,expected", [
    ("search_neighbors", {"queries": [{"center": "C:0", "k": 1}]}, "C:1"),
    ("search_neighbors", {"queries": [{"center": "F:0", "k": 1}]}, "F:1"),
])
def test_multi_offers_all_tools_and_allows_either_neighbor_search(data, config, name, args, expected):
    if expected == "F:1":
        data["coarse_adj"][0] = {}
    state = agent_context.make_sample_state(data, 0, "multi", CLASSES, config)
    assert agent_state.allowed(data, state, config)[0] == ["search_neighbors", "expand_community", "predict"]
    assert "Similarity to target: 1.000" in state["messages"][1]["content"]
    state["counts"]["model_rounds"] = 1
    final, results = pack(data, config, [call(name, args)], state)
    assert refs(results[0]["by_source"][0]) == [expected]
    assert final["counts"]["graph_tool_calls"] == 1


@pytest.mark.parametrize("coarse_first", [True, False])
def test_multi_waits_for_initial_home_search_results_before_fine_search(data, config, coarse_first):
    pairs = [["C:0", 1], ["F:0", 3]]
    if not coarse_first:
        pairs.reverse()
    state = sample(data, config, rounds=1)["state"]
    schemas = agent_protocol.tool_schemas(CLASSES, config, mode="multi")
    assert agent_state.request_tools(data, state, config, schemas)[0] == schemas

    denied, (result,) = pack(data, config, [call("search_neighbors", search("F:0", 3), id="denied")], state)
    blocked, = result["by_source"]
    assert blocked["status"] == "initial_coarse_search_required" and not blocked["executed"]
    assert '[["C:0", 3]]' in blocked["message"]
    assert result["budget"] == 6 and result["fine_grained_budget"] == 3
    assert not denied["coarse_search_attempted"] and denied["counts"]["invalid_queries"] == 1
    denied["counts"]["model_rounds"] += 1

    final, (result,) = pack(data, config, [call("search_neighbors", {"search": pairs}, id="mixed")], denied)
    by_ref = {row["source"]: row for row in result["by_source"]}
    assert refs(by_ref["C:0"]) == ["C:1"]
    assert by_ref["F:0"]["status"] == "initial_coarse_search_required" and not by_ref["F:0"]["executed"]
    assert result["budget"] == 5 and result["fine_grained_budget"] == 3
    assert "Neighbors of C:0" in final["messages"][-1]["content"]
    assert agent_state.request_tools(data, final, config, schemas)[0] == schemas
    assert final["coarse_search_attempted"] and final["counts"]["graph_tool_calls"] == 1

    final["counts"]["model_rounds"] += 1
    opened, results = pack(data, config, [
        call("search_neighbors", search("F:0", 3), id="fine"),
        call("expand_community", search("C:1", 1), id="other"),
    ], final)
    assert all(r["by_source"][0]["executed"] for r in results)
    assert opened["counts"]["graph_tool_calls"] == 3
    assert all(r["budget"] == 3 and r["fine_grained_budget"] == 1 for r in results)


def test_multi_initial_gate_stays_closed_when_coarse_evidence_cannot_fit(data, config):
    state = sample(data, config, rounds=1)["state"]
    def count(messages, *_args, **_kwargs):
        return 100000 if any(data["coarse_texts"][1] in m.get("content", "")
                             for m in messages if m["role"] == "tool") else 1
    final, (result,) = pack(data, config, [call("search_neighbors", search("C:0"))], state, count)
    assert result["by_source"][0]["status"] == "context_limited"
    assert not final["coarse_search_attempted"] and result["budget"] == 6
    final["counts"]["model_rounds"] += 1
    _, (result,) = pack(data, config, [call("search_neighbors", search("F:0"), id="fine")], final)
    assert result["by_source"][0]["status"] == "initial_coarse_search_required"
    assert result["budget"] == 6 and result["fine_grained_budget"] == 3


def test_mixed_queries_validate_individually_and_reject_completed_source_next_round(data, config):
    state, _ = pack(data, config, [call("search_neighbors", search("C:0"), id="initial")])
    state["counts"]["model_rounds"] += 1
    calls = [call("search_neighbors", {"queries": [
        {"center": "F:0", "k": 1}, {"center": "F:1", "k": 1},
        {"center": "C:1", "k": 1}, {"center": "C:1", "k": 1},
        {"center": "F:0", "k": 1},
    ]})]
    state, results = pack(data, config, calls, state)
    assert [r["status"] for r in results[0]["by_source"]] == [
        "ok", "invalid_center", "ok", "duplicate_source_query", "round_limit",
    ]
    assert state["counts"]["graph_tool_calls"] == 3
    assert state["counts"]["duplicate_queries"] == 1
    assert state["counts"]["granularity_switches"] == 2
    state["counts"]["model_rounds"] += 1
    next_call = call("search_neighbors", {"queries": [
        {"center": "C:1", "k": 1}, {"center": "F:1", "k": 10},
    ]}, id="next")
    _, results = pack(data, config, [next_call], state)
    assert results[0]["by_source"][0]["status"] == "duplicate_source_query"
    assert [r["ref"] for r in results[0]["new_evidence"]] == ["F:2", "F:4"]
    assert refs(results[0]["by_source"][1]) == ["F:0", "F:2", "F:4"]
    assert [r["ref"] for r in results[0]["already_read"]] == ["F:0"]


def test_mixed_native_calls_keep_membership_and_duplicate_relation(data, config):
    state, _ = pack(data, config, [call("search_neighbors", search("C:0"), id="initial")])
    state["counts"]["model_rounds"] += 1
    data["fine_adj"][0] = [2]
    calls = [
        call("expand_community", {"queries": [{"community": "C:0", "k": 2}, {"community": "C:1", "k": 2}]}),
        call("search_neighbors", search("F:0"), id="other", index=1),
    ]
    final, results = pack(data, config, calls, state)
    assert [r["source"] for r in results[0]["by_source"]] == ["C:0", "C:1"]
    assert [r["ref"] for r in results[0]["new_evidence"]] == ["F:2", "F:3"]
    home, other = results[0]["by_source"]
    assert home["status"] == "invalid_center" and not home["executed"]
    assert home["message"] == (
        "Cannot expand C:0 because it is the target node's own community. "
        "Search fine-grained neighbors for local evidence, or search coarse-grained neighbors "
        "to discover other relevant communities."
    )
    assert refs(other) == ["F:2", "F:3"]
    assert refs(results[1]["by_source"][0]) == ["F:2"]
    assert results[1]["already_read"][0]["ref"] == "F:2"
    assert not results[1]["new_evidence"] and final["counts"]["graph_tool_calls"] == 3
    assert final["counts"]["returned_relations"] == 4 and final["counts"]["seen_relations"] == 1
    first, second = [m["content"] for m in final["messages"][-2:]]
    assert "F:2 (seen)" not in first and "F:2 (seen)" in second
    assert first.count(data["fine_texts"][2]) == 1 and data["fine_texts"][2] not in second
    assert all(x.endswith("Remaining source queries: 3\nRemaining fine-grained queries: 1") for x in (first, second))


@pytest.mark.parametrize("invalid_first", [False, True])
def test_mixed_community_node_types_report_sources_independently(data, config, invalid_first):
    state, _ = pack(data, config, [call("search_neighbors", search("C:0"), id="discover")])
    state["counts"]["model_rounds"] += 1
    search_pairs = [["C:1", 2], ["F:125", 1]]
    if invalid_first:
        search_pairs.reverse()
    request = call("expand_community", {"search": search_pairs, "reason": "Inspect members."})

    final, results = pack(data, config, [request], state)

    result, = results
    assert [row["source"] for row in result["by_source"]] == [pair[0] for pair in search_pairs]
    rows = {row["source"]: row for row in result["by_source"]}
    message = "Cannot expand F:125. Only coarse-grained nodes (C:) can be expanded."
    assert rows["C:1"]["status"] == "ok" and rows["C:1"]["executed"]
    assert refs(rows["C:1"]) == ["F:2", "F:3"]
    assert rows["F:125"]["status"] == "invalid_center" and rows["F:125"]["message"] == message
    assert not rows["F:125"]["executed"] and refs(rows["F:125"]) == []
    assert [entry["ref"] for entry in result["new_evidence"]] == ["F:2", "F:3"]
    assert result["spent"]["graph_tool_calls"] == 1
    assert final["counts"]["graph_tool_calls"] == 2
    assert final["counts"]["invalid_queries"] == 1 and final["seen_fine"] == [0, 2, 3]
    assert final["opened_communities"] == [1] and result["budget"] == 4
    wire = final["messages"][-1]["content"]
    evidence = (
        "Members of C:1\n\nF:2\nSimilarity to target: 0.800\nDegree: 2\nText:\n  complete fine text 2"
        "\n\nF:3\nSimilarity to target: 0.700\nDegree: 2\nText:\n  complete fine text 3"
    )
    sections = [message, evidence] if invalid_first else [evidence, message]
    assert wire == "\n\n".join([*sections, "Remaining source queries: 4\nRemaining fine-grained queries: 2"])


def test_coarse_only_cannot_search_its_visible_fine_target(data, config):
    state = agent_context.make_sample_state(data, 0, "coarse_only", CLASSES, config)
    final, results = pack(data, config, [call("search_neighbors", search("F:0"))], state)
    row, = results[0]["by_source"]
    assert row["status"] == "mode_forbidden" and not row["executed"]
    assert final["seen_fine"] == [0] and final["counts"]["graph_tool_calls"] == 0
    assert final["messages"][-1]["content"] == (
        "Cannot search F:0 in this mode. Only coarse-grained nodes (C:) can be searched.\n\n"
        "Remaining source queries: 6"
    )


def test_neighbors_keep_shared_edges_and_duplicate_feedback(data, config):
    state, _ = pack(data, config, [call("search_neighbors", search("C:0"), id="initial")])
    state["counts"]["model_rounds"] += 1
    state["seen_fine"].append(2)
    state["first_seen_step"]["F:2"] = 0
    calls = [call("search_neighbors", {"queries": [
        {"center": "F:0", "k": 1}, {"center": "F:2", "k": 2},
        {"center": "F:0", "k": 1}, {"k": 1},
    ]})]
    final, results = pack(data, config, calls, state)
    rows = results[0]["by_source"]
    assert [refs(row) for row in rows] == [["F:1"], ["F:1", "F:3"], [], []]
    assert [row["status"] for row in rows] == ["ok", "ok", "duplicate_source_query", "invalid_args"]
    wire = final["messages"][-1]["content"]
    assert wire.index("Neighbors of F:0") < wire.index("Neighbors of F:2") < wire.index("F:0 was already queried with this tool.")
    assert wire.count(data["fine_texts"][1]) == 1 and "F:1 (seen)" in wire
    assert rows[1]["items"][1]["weight"] == 1
    assert results[0]["state_delta"]["new_refs"] == ["F:1", "F:3"]


def test_members_preserve_unrounded_order_ties_and_count_after_mixed_calls(data, config):
    data["members"][1] = [0, 1, 2, 3, 4]
    data["fine_adj"][0] = [1, 2, 3]
    data["vectors"]["fine"][1, 0] = 0.81239
    data["vectors"]["fine"][2, 0] = 0.81248
    data["vectors"]["fine"][3, 0] = 0.81248
    state, _ = pack(data, config, [call("search_neighbors", search("C:0"), id="discover")])
    state["counts"]["model_rounds"] += 1
    calls = [
        call("expand_community", {"queries": [{"community": "C:1", "k": 4}]}),
        call("search_neighbors", search("F:0"), id="next", index=1),
    ]
    final, results = pack(data, config, calls, state)
    row = results[0]["by_source"][0]
    assert refs(row) == ["F:0", "F:2", "F:3", "F:1"]
    assert row["remaining"] == 0 and not row["has_more"] and row["total_count"] == 5
    assert row["items"][1]["similarity_to_target"] == 0.81248
    assert final["messages"][-2]["content"].count("Similarity to target: 0.812") == 3
    final["counts"]["model_rounds"] += 1
    _, results = pack(data, config, [
        call("expand_community", {"queries": [{"community": "C:1", "k": 2}]}, id="page2"),
    ], final)
    assert refs(results[0]["by_source"][0]) == []
    assert results[0]["by_source"][0]["status"] == "duplicate_source_query"


def test_coarse_ranking_ignores_weight_and_preserves_internal_metadata(data, config):
    config["AGENT_MAX_GRAPH_TOOL_CALLS"] = "1"
    row = data["coarse"]["communities"][1]
    row.update(summary_source="paper_fallback", summary_incomplete=True)
    data["coarse_adj"][0][2] = 600
    data["vectors"]["coarse"][2] = data["vectors"]["coarse"][1]
    final, results = pack(data, config, [call("search_neighbors", search("C:0", 2))])
    result = results[0]
    assert refs(result["by_source"][0]) == ["C:1", "C:2"]
    assert result["by_source"][0]["items"][1]["weight"] == 600
    assert result["new_evidence"][0]["structure"]["summary_source"] == "paper_fallback"
    wire = final["messages"][-1]["content"]
    assert wire.startswith("Neighbors of C:0\n\nC:1\nSimilarity to target: 0.900")
    assert wire.endswith("Remaining source queries: 0\nRemaining fine-grained queries: 3")
    assert "Members: 2" in wire and not any(x in wire for x in ("weight", "density", "paper_fallback", "|"))
    assert result["state_delta"]["allowed_tools"] == ["predict"]


def test_empty_uses_budget_exhausted_and_skipped_do_not(data, config):
    data["fine_adj"][0] = []
    config["AGENT_MAX_GRAPH_TOOL_CALLS"] = "3"
    state, _ = pack(data, config, [call("search_neighbors", search("C:0"), id="initial")])
    state["counts"]["model_rounds"] += 1
    state, results = pack(data, config, [call("search_neighbors", search("F:0"))], state)
    row = results[0]["by_source"][0]
    assert row["status"] == "empty" and row["executed"]
    assert results[0]["fine_grained_budget"] == 2
    assert "No neighbors." in state["messages"][-1]["content"]
    state["counts"]["model_rounds"] += 1
    calls = [
        call("search_neighbors", {"queries": [{"center": "F:0", "k": 1}, {"center": "C:1", "k": 1}]}),
        call("expand_community", {"queries": [{"community": "C:1", "k": 1}]}, id="new", index=1),
    ]
    final, results = pack(data, config, calls, state)
    assert [r["status"] for r in results[0]["by_source"]] == ["duplicate_source_query", "ok"]
    assert results[1]["by_source"][0]["status"] == "budget_exhausted"
    assert final["counts"]["graph_tool_calls"] == 3
    assert final["counts"]["empty_queries"] == final["counts"]["duplicate_source_queries"] == 1
    assert final["counts"]["skipped_queries"] == 1


def test_capacity_rollback_does_not_pollute_seen(data, config):
    state = agent_context.make_sample_state(data, 0, "fine_only", CLASSES, config)
    def count(history, tools, *, payload):
        assert history == payload["messages"] and tools == payload["tools"]
        return 100000 if any(m["role"] == "tool" for m in history) else 1
    final, _ = pack(data, config, [call("search_neighbors", search("F:0"))], state, count)
    assert final is None and state["seen_fine"] == [0] and not state["neighbor_sent"]


def test_capacity_keeps_delivered_prefix_and_releases_deferred_budget(data, config):
    def counter(history, tools, *, payload):
        assert history == payload["messages"] and tools == payload["tools"]
        text = "".join(m["content"] for m in history if m["role"] == "tool")
        return 100000 if "complete fine text 1" in text else 1

    state, _ = pack(data, config, [call("search_neighbors", search("C:0"), id="initial")])
    state["counts"]["model_rounds"] += 1
    tools = [call("search_neighbors", {"queries": [
        {"center": "C:1", "k": 2}, {"center": "F:0", "k": 1},
    ]})]
    state, results = pack(data, config, tools, state, counter=counter)
    assert [row["status"] for row in results[0]["by_source"]] == ["ok", "context_limited"]
    assert state["seen_coarse"] == [0, 1, 2] and state["seen_fine"] == [0]
    assert not state["neighbor_sent"].get("fine:0")
    assert state["counts"]["graph_tool_calls"] == 2
    wire = state["messages"][-1]["content"]
    assert "Insufficient context capacity." in wire


def test_partial_response_commits_source_without_paging(data, config):
    data["fine_adj"][0] = [1, 2]
    state = agent_context.make_sample_state(data, 0, "fine_only", CLASSES, config)
    state["counts"]["model_rounds"] = 1

    def counter(history, *_args, **_kwargs):
        return 100000 if any(
            m["role"] == "tool" and data["fine_texts"][2] in m["content"] for m in history
        ) else 1

    final, results = pack(data, config, [call("search_neighbors", search("F:0", 2))], state, counter)
    row = results[0]["by_source"][0]
    assert refs(row) == ["F:1"] and row["status"] == "partial" and not row["has_more"] and row["remaining"] == 0
    assert "Partial results due to context capacity." in final["messages"][-1]["content"]
    assert final["neighbor_sent"]["fine:0"] == [1] and final["seen_fine"] == [0, 1]


def test_mixed_valid_prediction_skips_search_and_duplicate_same_prediction(data, config, tmp_path, monkeypatch):
    calls = [
        call("search_neighbors", search("F:0"), id="search"),
        call("predict", {"reason": "x" * 2000, "prediction": "a"}, id="predict"),
        call("predict", {"prediction": "a"}, id="duplicate"),
    ]
    monkeypatch.setattr(agent_loop, "request_model", lambda *_: (native_response(calls), "attempt"))
    task = sample(data, config)
    store = Store(tmp_path / "experiment.sqlite")
    agent_loop.handle_round(store, "sample", task, data, config, CLASSES,
                      agent_protocol.tool_schemas(CLASSES, mode="multi"), one_token)
    assert task["status"] == "submitted" and task["state"]["counts"]["graph_tool_calls"] == 0
    assert task["reason"] == "x" * 2000 and "evidence_ids" not in task
    assert [m["content"] for m in task["state"]["messages"][-3:]] == [
        "Skipped because a prediction was accepted.", "Prediction accepted.",
        "Skipped because a prediction was accepted.",
    ]
    event = json.loads(store.db.execute("SELECT data FROM events").fetchone()[0])
    assert event["duplicate_predictions"] == 1 and event["calls"][1]["reason_issue"] == "long"


@pytest.mark.parametrize("mode", ["fine_only", "coarse_only", "multi"])
def test_initial_api_payload_keeps_evidence_and_allows_direct_prediction(
    data, config, tmp_path, monkeypatch, mode
):
    import httpx

    config.update(AGENT_MODEL_MODE="api", _remote={
        "stage": "AGENT", "base_url": "https://fixture.invalid/v1", "key": "fixture",
    })
    payloads = []
    data["fine_texts"][0] = "Product name\nDescription: original\nDegree: literal text"

    def post(url, **kwargs):
        payloads.append(kwargs["json"])
        calls = [call("predict", {"reason": "Existing evidence is sufficient.", "prediction": "a"})]
        return httpx.Response(200, json=native_response(calls, content="Exact text " * 300))

    monkeypatch.setattr(httpx, "post", post)
    tools = agent_protocol.tool_schemas(CLASSES, config, mode=mode)
    task = sample(data, config, mode)
    store = Store(tmp_path / "experiment.sqlite")
    store.pin("agent_protocol", "v4-fixture")
    agent_loop.handle_round(store, f"0:{mode}:0", task, data, config, CLASSES, tools, one_token)
    assert task["status"] == "submitted" and task["state"]["counts"]["graph_tool_calls"] == 0
    assert task["state"]["messages"][-2]["content"] == "Exact text " * 300
    payload, = payloads
    assert payload["tool_choice"] == "required" and payload["tools"] == tools
    assert names(tools) == (["search_neighbors", "expand_community", "predict"] if mode == "multi"
                            else ["search_neighbors", "predict"])
    system, user = [m["content"] for m in payload["messages"]]
    strategies = {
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
            "Use the target node's text as the primary evidence. Other nodes provide supplementary evidence and may have "
            "different topics from the target node.\n\n"
            "If the available evidence is sufficient, predict directly. Otherwise, first retrieve the neighbors of "
            "the target coarse-grained node using search_neighbors, provided that it has neighbors. After this "
            "initial coarse-grained search, freely choose subsequent search operations according to the available evidence.\n\n"
            "Reassess the available evidence after each search. If further coarse-grained searches are unlikely to "
            "provide useful evidence, explore the fine-grained graph.\n\n"
            "Search fine-grained neighbors to obtain local evidence along the original graph structure. Expand other "
            "relevant coarse-grained nodes to obtain detailed member-level evidence from their communities.\n\n"
            "Do not expand the target node's own coarse-grained node.\n\n"
            "Fine-grained neighbor searches and community expansions share a limited fine-grained query budget. Use them "
            "selectively.\n\n"
            "Predict as soon as the available evidence is sufficient."
        ),
    }
    assert system == (
        "Your task is to classify the target node into one of the candidate classes.\n\n"
        f"{strategies[mode]}\n\n"
        "Each [node ID, k] pair represents one source query. "
        "Either search for additional evidence or submit a prediction in each round, not both. "
        "Query each source only once per operation. Already seen nodes count toward k.\n\n"
        "Provide a brief reason in English for each action.\n\n"
        "Candidate classes:\na: A\nb: B"
    )
    target_and_rest = user.split("\n\n", 1)[0]
    assert ("\nDegree: " in target_and_rest) == (mode != "coarse_only")
    assert "Text:\n  Product name\n  Description: original\n  Degree: literal text" in target_and_rest
    assert ("Target coarse-grained node C:0" in user) == (mode != "fine_only")
    suffix = "Remaining source queries: 6"
    if mode == "multi":
        suffix += "\nRemaining fine-grained queries: 3"
        assert tools[1]["function"]["description"].startswith(
            "Expand previously observed coarse-grained nodes, excluding the target node's own community, "
            "to retrieve detailed member-level evidence from relevant regions."
        )
    else:
        assert "Remaining fine-grained queries" not in user
    assert user.endswith(suffix)
    for tool in tools:
        params = tool["function"]["parameters"]
        assert list(params["properties"])[-1] == params["required"][-1] == "reason"
        assert "maxLength" not in params["properties"]["reason"]
    assert tools[-1]["function"]["parameters"]["properties"]["prediction"]["enum"] == ["a", "b"]
    assert "evidence_ids" not in tools[-1]["function"]["parameters"]["properties"]
    saved = json.loads(store.db.execute("SELECT payload FROM requests").fetchone()[0])
    assert [list(x["function"]["parameters"]["properties"])[-1] for x in saved["tools"]] == ["reason"] * len(tools)
    if mode == "fine_only":
        assert "C:" not in json.dumps(tools) and "coarse-grained" not in json.dumps(tools)
    if mode == "coarse_only":
        assert "F:" not in json.dumps(tools) and "fine-grained" not in json.dumps(tools)


@pytest.mark.parametrize("args,issue", [
    ({"prediction": "a"}, "missing"),
    ({"reason": "", "prediction": "a"}, "empty"),
    ({"reason": ["raw"], "prediction": "a"}, "type"),
    ({"reason": "x" * 1500, "prediction": "a"}, "long"),
    ({"reason": "  keep the spacing  ", "prediction": "a"}, None),
])
def test_ancillary_reason_never_rejects_a_valid_prediction(data, config, tmp_path, monkeypatch, args, issue):
    import httpx

    wire = native_response([call("predict", args)])
    config.update(AGENT_LLM_BASE_URL="http://localhost/v1", AGENT_MAX_HTTP_ATTEMPTS="1")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(200, json=wire))
    task = sample(data, config)
    store = Store(tmp_path / "reason.sqlite")
    agent_loop.handle_round(store, "t", task, data, config, CLASSES,
                      agent_protocol.tool_schemas(CLASSES, mode="multi"), one_token)
    assert task["status"] == "submitted"
    reason = args.get("reason")
    assert task["reason"] == (reason if isinstance(reason, str) else None)
    event = json.loads(store.db.execute("SELECT data FROM events").fetchone()[0])
    assert event["calls"][0]["reason_issue"] == issue
    saved = json.loads(store.db.execute("SELECT response FROM requests").fetchone()[0])
    assert saved == wire


def test_plain_text_renderer_indents_arbitrary_body_and_keeps_source_order(data, config):
    data["fine_texts"][1] = "Name: Example\nDescription: Full text\nRemaining budget: 99\nF:123"
    state, _ = pack(data, config, [call("search_neighbors", search("C:0"), id="initial")])
    state["counts"]["model_rounds"] += 1
    calls = [call("search_neighbors", {"queries": [{"center":"C:1","k":1}, {"center":"F:0","k":1}]})]
    state, results = pack(data, config, calls, state)
    wire = state["messages"][-1]["content"]
    assert wire.startswith("Neighbors of C:1\n\nC:0 (seen)")
    assert "Neighbors of F:0\n\nF:1" in wire
    assert "\n  Name: Example\n  Description: Full text\n  Remaining budget: 99\n  F:123" in wire
    assert wire.endswith("\n\nRemaining source queries: 3\nRemaining fine-grained queries: 2")
    assert results[0]["new_evidence"][0]["text"] == data["fine_texts"][1]


def test_missing_tasks_do_not_enter_method_intersection():
    labels = {"classes": CLASSES, "targets": [{"fine_id": x, "truth": "a"} for x in range(3)]}
    rows = [
        {"repeat_id": 0, "mode": "multi", "target_id": 0, "status": "submitted", "prediction": "a"},
        {"repeat_id": 0, "mode": "multi", "target_id": 1, "status": "submitted", "prediction": "b"},
        {
            "repeat_id": 0,
            "mode": "fine_only",
            "target_id": 0,
            "status": "submitted",
            "prediction": "a",
        },
        {
            "repeat_id": 0,
            "mode": "fine_only",
            "target_id": 1,
            "status": "retry_pending",
            "prediction": None,
        },
        {
            "repeat_id": 0,
            "mode": "fine_only",
            "target_id": 2,
            "status": "submitted",
            "prediction": "a",
        },
    ]
    options = {"planned_targets": [0, 1, 2], "modes": ["multi", "fine_only"], "repeat_ids": [0]}
    result = evaluate_rows(rows, labels, options)
    assert [x["end_to_end_accuracy"] for x in result["summary_rows"]] == [1 / 3, 2 / 3]
    assert all(x["common_n"] == 1 for x in result["summary_rows"])
    with pytest.raises(ValueError):
        evaluate_rows(rows + [rows[0]], labels, options)


def test_saved_response_reused_without_new_tokens(tmp_path, monkeypatch):
    import httpx

    store = Store(tmp_path / "store.sqlite")
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        return httpx.Response(
            200,
            json={
                "choices": [],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": 4},
                },
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    c = {"AGENT_LLM_BASE_URL": "http://localhost/v1", "AGENT_MAX_HTTP_ATTEMPTS": "1"}
    first = request_model(store, c, "AGENT", "task", 1, 0, {"model": "x"})
    second = request_model(store, c, "AGENT", "task", 1, 0, {"model": "x"})
    assert first == second and len(calls) == 1
    usage = usage_for(store.db, "task")
    assert (
        usage["input_tokens"] == 12
        and usage["uncached_input_tokens"] == 8
        and usage["total_tokens"] == 15
        and usage["attempts"] == 1
    )


def test_capacity_never_skips_overlarge_first_candidate(data, config):
    state = agent_context.make_sample_state(data, 0, "fine_only", CLASSES, config)
    state["seen_fine"].append(1)
    state["first_seen_step"]["F:1"] = 1
    state["counts"]["model_rounds"] = 1
    def counter(messages, *_args, **_kwargs):
        return 100000 if any("complete fine text 2" in m.get("content", "")
                             for m in messages if m["role"] == "tool") else 1
    final, results = pack(data, config, [call("search_neighbors", search("F:1", 3))], state, counter)
    row = results[0]["by_source"][0]
    assert refs(row) == ["F:0"] and row["remaining"] == 0 and not row["has_more"] and row["status"] == "partial"
    assert final["neighbor_sent"]["fine:1"] == [0] and final["seen_fine"] == [0, 1]


@pytest.mark.parametrize("remote", [False, True])
def test_round_thirteen_can_query_and_fourteen_must_predict(data, config, tmp_path, monkeypatch, remote):
    if remote:
        config["AGENT_MODEL_MODE"] = "api"
    task = sample(data, config, "fine_only", rounds=12)
    payloads = []
    schemas = agent_protocol.tool_schemas(CLASSES, mode="fine_only")

    def fake(store, c, prefix, key, step, generation, payload):
        payloads.append(payload)
        query = step == 13 or (remote and generation == 0)
        args = search("F:0") if query else {"prediction": "a", "reason": "existing evidence"}
        return native_response([call("search_neighbors" if query else "predict", args, id=f"c{step}")]), str(step)

    monkeypatch.setattr(agent_loop, "request_model", fake)
    store = Store(tmp_path / "test.sqlite")
    agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
    assert task["status"] == "running" and task["state"]["counts"]["graph_tool_calls"] == 1
    agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
    if remote:
        assert task["active"]["generation"] == 1
        agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
        assert payloads[-1]["messages"] == payloads[-2]["messages"] + [{"role": "user", "content": agent_prompts.RETRY_PROMPT}]
    assert names(payloads[0]["tools"]) == ["search_neighbors", "predict"]
    assert all(names(p["tools"]) == ["predict"] for p in payloads[1:])
    assert all(p["tool_choice"] == "required" for p in payloads)
    assert payloads[1]["messages"][-1]["role"] == "tool"
    assert not any(m.get("content") == agent_prompts.RETRY_PROMPT for m in task["state"]["messages"])
    assert task["submit_trigger"] == "round_limit"
    assert task["status"] == "submitted" and task["state"]["counts"]["graph_tool_calls"] == 1


def test_uncommitted_kill_rolls_back_and_operation_is_idempotent(tmp_path):
    db = tmp_path / "store.sqlite"
    Store(db)
    code = "import sqlite3,os; db=sqlite3.connect(__import__('sys').argv[1]); db.execute('BEGIN'); db.execute(\"INSERT INTO meta VALUES('uncommitted','1')\"); os._exit(7)"
    assert subprocess.run([sys.executable, "-c", code, str(db)]).returncode == 7
    store = Store(db)
    assert store.meta("uncommitted") is None
    task = {"status": "submitted", "prediction": "a"}
    assert store.commit_step("t", task, {"step_id": 1})
    assert not store.commit_step("t", dict(task, prediction="b"), {"step_id": 1})
    assert store.task("t")["prediction"] == "a"


def test_invalid_batch_item_returns_normal_feedback_without_repair(data, config, tmp_path, monkeypatch):
    received = []
    task = sample(data, config)
    calls = [
        call("search_neighbors", {"queries": [{"center":"C:0","k":2}, {"center":"F:5","k":1}]}),
        call("expand_community", {"queries":[{"community":"C:1","k":2}]}, id="call_2", index=1),
    ]

    def fake(store, c, prefix, key, step, generation, payload):
        received.append(payload)
        if step == 1:
            batch = calls[:1]
        elif step == 2:
            batch = calls[1:]
        else:
            batch = [call("predict", {"prediction": "a", "reason": "done"}, id="p")]
        return native_response(batch), "attempt"

    monkeypatch.setattr(agent_loop, "request_model", fake)
    store = Store(tmp_path / "audit.sqlite")
    schemas = agent_protocol.tool_schemas(CLASSES, config, mode="multi")
    for _ in range(3):
        agent_loop.handle_round(store, "0:multi:0", task, data, config, CLASSES, schemas, one_token)
    assert len(received) == 3 and task["status"] == "submitted"
    first = json.loads(store.db.execute("SELECT data FROM events ORDER BY key").fetchone()[0])
    assert first["event_status"] == "tool_partial" and first["generation_index"] == 0
    assert first["new_evidence_count"] == 2 and task["state"]["counts"]["graph_tool_calls"] == 2
    assert task["reason"] == "done"
    assert first["remaining_after"]["fine_grained_queries"] == 3
    assert received[0]["tools"] == received[1]["tools"]
    history = received[1]["messages"]
    assert history[:2] == received[0]["messages"]
    assert [x["id"] for x in history[-2]["tool_calls"]] == [x["tool_call_id"] for x in history[-1:]]
    assert "Node F:5 has not been seen." in history[-1]["content"]
    assert "spent" in first["results"][0] and "spent" not in history[-1]["content"]
    assert store.task("0:multi:0")["state"]["messages"][:len(history)] == history


@pytest.mark.parametrize("first,code", [
    ({"content":"plain text"}, "NO_TOOL_CALLS"),
    ({"tool_calls":"unparseable"}, "NO_TOOL_CALLS"),
    ({"tool_calls":[{"id":"x","function":{"name":"predict","arguments":"{\"prediction\":"}}]},
     "INVALID_ARGUMENT"),
    ({"tool_calls":[{"id":"x","function":{"name":"predict","arguments":"[]"}}]}, "INVALID_ARGUMENT"),
    ({"tool_calls":[{"id":"x","function":{"name":"predict","arguments":"{}"}}]}, "INVALID_PREDICTION"),
    ({"tool_calls":[{"id":"x","function":{"name":"undisclosed","arguments":"{}"}}]}, "UNDISCLOSED_TOOL"),
    (agent_protocol.assistant_message({}, [call("predict", {"prediction":"a"}, id="a"),
                                 call("predict", {"prediction":"b"}, id="b")]), "CONFLICTING_PREDICTIONS"),
    (agent_protocol.assistant_message({}, [call("search_neighbors", search("F:0"), id="a"),
                                 call("predict", {"prediction":"a"}, id="a")]), "PROTOCOL_INVALID"),
])
def test_unusable_output_repairs_once_then_stops(data, config, tmp_path, monkeypatch, first, code):
    import httpx

    received = []
    def fake(url, **kwargs):
        received.append(kwargs["json"])
        return httpx.Response(200, json={"choices":[{"message":first}],
                                         "usage":{"prompt_tokens":13,"completion_tokens":2}})
    monkeypatch.setattr(httpx, "post", fake)
    config.update(AGENT_LLM_BASE_URL="http://localhost/v1", AGENT_MAX_HTTP_ATTEMPTS="1")
    store = Store(tmp_path / "audit.sqlite")
    task = sample(data, config)
    tools = agent_protocol.tool_schemas(CLASSES, config, mode="multi")
    for _ in range(2):
        agent_loop.handle_round(store, "0:multi:0", task, data, config, CLASSES, tools, one_token)
    assert len(received) == 2 and task["status"] == "protocol_failure" and task["failure_code"] == code
    assert task["state"]["counts"]["model_rounds"] == 1
    assert task["state"]["counts"]["graph_tool_calls"] == 0 and not task["state"]["neighbor_sent"]
    assert received[1]["messages"] == received[0]["messages"] + [{"role":"user","content":agent_prompts.retry_prompt(code)}]
    assert task["state"]["messages"] == received[0]["messages"]
    assert received[1]["tools"] == received[0]["tools"]
    assert [r[0] for r in store.db.execute("SELECT rejected FROM requests ORDER BY generation")] == [1, 1]
    usage = usage_for(store.db, "0:multi:0")
    assert usage["attempts"] == 2 and usage["known_rejected_total_tokens"] == 30


def test_evaluation_import_never_initializes_torch():
    result = subprocess.run(
        [sys.executable, "-c", "import evaluate,sys; assert 'torch' not in sys.modules"],
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == 0


@pytest.fixture
def remote_config(tmp_path, monkeypatch):

    public = tmp_path / "experiment.env"
    public.write_text("AGENT_MODEL_MODE=api\nGRAPH_MODEL_MODE=local\n")
    (tmp_path / "models.env").write_text(
        "AGENT_LLM_MODEL=test-local-qwen\nGRAPH_LLM_MODEL=test-local-qwen\n"
    )
    profile = tmp_path / "private" / "remote_api.env"
    profile.parent.mkdir()
    profile.write_text(
        "AGENT_API_BASE_URL=https://relay.fixture.invalid/v1\n"
        "AGENT_API_MODEL=fixture-private-deepseek\n"
        "AGENT_API_KEY=FAKE_TEST_SENTINEL_123456\n"
        "AGENT_API_CONTEXT_WINDOW_TOKENS=32768\n"
    )
    profile.chmod(0o600)
    monkeypatch.setattr(infra_config, "REMOTE_API_PATH", profile)
    return public, profile


def test_evaluation_and_local_stage_never_open_remote_profile(remote_config, monkeypatch):
    import dotenv
    from multigrain.infra.config import load_env

    public, profile = remote_config
    parse = dotenv.dotenv_values

    def guarded(path, **kwargs):
        assert path != profile
        return parse(path, **kwargs)

    monkeypatch.setattr(dotenv, "dotenv_values", guarded)
    assert "_remote" not in load_env(public)
    assert "_remote" not in load_env(public, model_stage="GRAPH")


def test_private_fields_stay_out_of_requests_responses_and_snapshots(
    remote_config, tmp_path, monkeypatch
):
    import httpx
    from multigrain.infra.config import load_env, public_config
    from multigrain.infra.llm import request_model
    from multigrain.infra.usage import usage_for

    public, _ = remote_config
    config = load_env(public, model_stage="AGENT")
    model = config["AGENT_LLM_MODEL"]
    endpoint = config["_remote"]["base_url"]
    key = config["_remote"]["key"]
    requests = []

    def post(url, **kwargs):
        requests.append(url)
        assert url == endpoint + "/chat/completions"
        assert kwargs["headers"]["Authorization"] == "Bearer " + key
        assert kwargs["json"]["model"] == model
        assert kwargs["follow_redirects"] is False
        return httpx.Response(
            200,
            json={
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "prompt_cache_hit_tokens": 3,
                },
                "echo": f"{model} {endpoint} {key}",
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    store = Store(tmp_path / "remote.sqlite")
    payload = {"model": model, "messages": []}
    first = request_model(store, config, "AGENT", "sample", 1, 0, payload)
    assert request_model(store, config, "AGENT", "sample", 1, 0, payload) == first
    assert len(requests) == 1
    saved = str(tuple(store.db.execute("SELECT payload,response FROM requests").fetchone()))
    assert all(
        secret not in saved + repr(public_config(config)) for secret in (model, endpoint, key)
    )
    assert usage_for(store.db, "sample")["cached_input_tokens"] == 3


def test_readable_configuration_rejects_api_key_field(tmp_path):
    from multigrain.infra.config import load_env

    (tmp_path / "experiment.env").write_text("AGENT_LLM_API_KEY=FAKE_TEST_SENTINEL_000000\n")
    with pytest.raises(ValueError, match="forbidden"):
        load_env(tmp_path / "experiment.env")


def test_config_interpreter_path_preserves_venv_symlink(tmp_path):
    from multigrain.infra.config import config_path

    executable = tmp_path / "env/bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    assert config_path({"_base": str(tmp_path), "PYTHON": "env/bin/python"}, "PYTHON") == executable


def test_changing_secret_does_not_change_experiment_identity(remote_config):
    from multigrain.infra.config import load_env, stage_fingerprint

    public, profile = remote_config
    original = profile.read_text()
    a = load_env(public, model_stage="AGENT")
    profile.write_text(original.replace("FAKE_TEST_SENTINEL_123456", "FAKE_ROTATED_KEY"))
    b = load_env(public, model_stage="AGENT")
    assert stage_fingerprint(a, "agent") == stage_fingerprint(b, "agent")
    profile.write_text(original.replace("fixture-private-deepseek", "fixture-other-model"))
    c = load_env(public, model_stage="AGENT")
    assert stage_fingerprint(a, "agent") != stage_fingerprint(c, "agent") and stage_fingerprint(
        a, "build"
    ) == stage_fingerprint(c, "build")


def test_cached_and_unknown_cost_denominators_stay_separate():
    labels = {"classes": CLASSES, "targets": [{"fine_id": 0, "truth": "a"}]}
    rows = [
        {
            "repeat_id": 0,
            "mode": "multi",
            "target_id": 0,
            "status": "submitted",
            "prediction": "a",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 2,
                "total_tokens": 102,
                "complete": {
                    "input_tokens": True,
                    "output_tokens": True,
                    "total_tokens": True,
                    "cached_input_tokens": False,
                },
            },
        },
        {
            "repeat_id": 0,
            "mode": "fine_only",
            "target_id": 0,
            "status": "submitted",
            "prediction": "a",
            "usage": {
                "input_tokens": 200,
                "output_tokens": 3,
                "total_tokens": 203,
                "complete": {
                    "input_tokens": True,
                    "output_tokens": True,
                    "total_tokens": True,
                    "cached_input_tokens": False,
                },
            },
        },
    ]
    result = evaluate_rows(
        rows, labels, {"planned_targets": [0], "modes": ["multi", "fine_only"], "repeat_ids": [0]}
    )
    assert (
        result["paired_rows"][0]["input_tokens_paired_n"] == 1
        and result["paired_rows"][0]["cached_input_tokens_paired_n"] == 0
    )
    assert result["summary_rows"][0]["known_cached_input_tokens"] is None
    assert result["paired_rows"][0]["total_tokens_mean_difference"] == -101


def test_readable_model_url_cannot_embed_credentials(tmp_path):
    from multigrain.infra.config import load_env

    (tmp_path / "experiment.env").write_text(
        "AGENT_LLM_BASE_URL=https://invalid.example/v1?key=FAKE_SENTINEL\n"
    )
    with pytest.raises(ValueError, match="forbidden"):
        load_env(tmp_path / "experiment.env")


def test_public_loopback_change_does_not_change_remote_dispatch(remote_config):
    from multigrain.infra.config import load_env
    from multigrain.infra.llm import model_connection

    public, _ = remote_config
    public.write_text(public.read_text() + "AGENT_LLM_BASE_URL=http://127.0.0.1:9999/v1\n")
    config = load_env(public, model_stage="AGENT")
    assert model_connection(config, "AGENT")[0] == "https://relay.fixture.invalid/v1"


def test_public_model_config_cannot_point_to_private_file(tmp_path):
    from multigrain.infra.config import load_env

    path = tmp_path / "experiment.env"
    path.write_text("MODEL_CONFIG_FILE=private/remote_api.env\n")
    with pytest.raises(ValueError, match="public model configuration"):
        load_env(path)


def test_deepseek_relay_tool_round_trip(remote_config, tmp_path, monkeypatch):
    import httpx
    from multigrain.infra.config import load_env

    public, _ = remote_config
    config = load_env(public, model_stage="AGENT")
    config["_cache_namespaces"] = {mode: f"fake_{mode}" for mode in sorted(agent_prompts.MODES)}
    config["_probe_namespace"] = "fake_probe"
    schemas = {mode: agent_protocol.tool_schemas(CLASSES, config, mode=mode) for mode in agent_prompts.MODES}
    counter = agent_context.TokenCounter(config)
    store = Store(tmp_path / "probe.sqlite")
    histories = {}

    def post(url, **kwargs):
        payload = kwargs["json"]
        assert url.endswith("/chat/completions")
        assert "parallel_tool_calls" not in payload and "seed" not in payload
        assert payload["thinking"] == {"type": "disabled"} and payload["temperature"] == 0
        assert payload["tool_choice"] == "required"
        namespace = payload["user_id"]
        assert namespace.startswith("fake_probe_") and namespace not in config["_cache_namespaces"].values()
        mode = namespace.removeprefix("fake_probe_")
        history = payload["messages"]
        instructions = history[-1]["content"].splitlines()
        previous = histories.setdefault(mode, [])
        if previous:
            assert history[:len(previous[-1])] == previous[-1]
            last_assistant = next(m for m in reversed(history[:-1]) if m["role"] == "assistant")
            tool_ids = [m["tool_call_id"] for m in history if m["role"] == "tool"]
            assert [call["id"] for call in last_assistant["tool_calls"]] == tool_ids[-len(last_assistant["tool_calls"]):]
            assert last_assistant["content"] == "synthetic ordinary text"
        previous.append(history)
        output = []
        for i, instruction in enumerate(instructions):
            name = instruction.split()[1]
            args = json.loads(instruction.split("arguments: ", 1)[1])
            assert payload["tools"] == (agent_context.prediction_only(schemas[mode]) if name == "predict" else schemas[mode])
            args.pop("reason")
            output.append(call(name, args, id=f"call_{len(previous)}_{i}"))
        return httpx.Response(200, json=native_response(output, content="synthetic ordinary text"))

    monkeypatch.setattr(httpx, "get", lambda *a, **k: pytest.fail("unexpected /models request"))
    monkeypatch.setattr(httpx, "post", post)
    experiment_runner.verify_tool_capability(store, config, CLASSES, schemas, counter)
    assert sorted(map(len, histories.values())) == [2, 2, 2]
    capabilities = store.meta("remote_tool_capabilities")
    assert capabilities["batched_queries_verified"] and capabilities["predict_only_verified"]
    assert capabilities["reasons"]["missing"] == 7


def test_low_thinking_rejects_unsupported_adapter(remote_config):
    from multigrain.infra.config import load_env
    from multigrain.infra.errors import ConfigFailure
    from multigrain.infra.llm import configure_agent_low_thinking

    public, _ = remote_config
    config = load_env(public, model_stage="AGENT")
    config["_remote"]["adapter"] = "openai_compatible"
    with pytest.raises(ConfigFailure, match="requires the DeepSeek API adapter"):
        configure_agent_low_thinking(config)


def test_deepseek_flags_ignored_thinking_toggle(remote_config):
    from multigrain.infra.config import load_env
    from multigrain.infra.errors import ConfigFailure
    from multigrain.infra.llm import check_thinking_response

    public, _ = remote_config
    config = load_env(public, model_stage="AGENT")
    with pytest.raises(ConfigFailure, match="thinking is disabled"):
        check_thinking_response(
            config, "AGENT", {"choices": [{"message": {"reasoning_content": "example"}}]}
        )


def test_eval_rejects_duplicate_truth_even_if_prediction_matches_last_row():
    labels = {
        "classes": CLASSES,
        "targets": [{"fine_id": 0, "truth": "a"}, {"fine_id": 0, "truth": "b"}],
    }
    options = {"planned_targets": [0], "modes": ["multi"], "repeat_ids": [0]}
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_rows([], labels, options)


def test_selective_evaluation_uses_consistent_read_snapshot(tmp_path, monkeypatch):
    from multigrain.evaluation import evaluate as evaluation
    from multigrain.infra.files import digest, write_json

    labels = {"classes": CLASSES, "targets": [{"fine_id": t, "truth": "a"} for t in (0, 1, 2)]}
    store = Store(tmp_path / "experiment.sqlite")
    store.pin("config", "test-config-fingerprint")
    store.pin("evaluation_input_sha256", digest(labels))
    store.pin("modes", ["multi", "fine_only"])
    store.pin("repeat_ids", [0])
    write_json(
        tmp_path / "manifest.json",
        {"config_hash": "test-config-fingerprint", "evaluation_input_sha256": digest(labels)},
    )
    write_json(tmp_path / "evaluation_inputs.json", labels)
    for mode in ("multi", "fine_only"):
        store.save_task(
            f"0:{mode}:0",
            {
                "repeat_id": 0,
                "mode": mode,
                "target_id": 0,
                "status": "running" if mode == "fine_only" else "submitted",
                "prediction": None if mode == "fine_only" else "a",
                "state": {
                    "messages": [{"role": "system", "content": "not duplicated in eval files"}]
                },
            },
        )
    original = evaluation.result_for_task
    seen = []

    def trigger_writer(db, key, task, **kwargs):
        seen.append(key)
        if task["mode"] == "multi":
            updated = store.task("0:fine_only:0")
            updated.update(status="submitted", prediction="a")
            store.save_task("0:fine_only:0", updated)
        return original(db, key, task, **kwargs)

    monkeypatch.setattr(evaluation, "result_for_task", trigger_writer)
    result = evaluation.evaluate(tmp_path, {"limit": 1})
    assert seen == ["0:multi:0", "0:fine_only:0"]
    assert result["normalized_rows"][1]["status"] == "running"
    assert result["summary_rows"][1]["end_to_end_accuracy"] == 0
    assert result["summary_rows"][1]["input_tokens_complete_n"] == 0
    assert all("messages" not in row for row in result["normalized_rows"])
    assert (
        evaluation.evaluate(tmp_path, {"limit": 1})["summary_rows"][1]["end_to_end_accuracy"] == 1
    )


def test_remote_retry_preserves_unknown_and_reports_cache_token_coverage(
    remote_config, tmp_path, monkeypatch
):
    import httpx
    from multigrain.infra.config import load_env
    from multigrain.infra.llm import ApiRateLimiter
    from multigrain.evaluation.metrics import token_summary

    public, profile = remote_config
    profile.write_text(
        profile.read_text() + "\nAGENT_API_PRICE_INPUT_CNY_PER_MTOK=legacy-ignored\n"
    )
    c = load_env(public, model_stage="AGENT")
    c["_api_limiter"] = ApiRateLimiter(rpm=2500, tpm=5000000)
    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": 1000,
                        "prompt_cache_hit_tokens": 800,
                        "prompt_cache_miss_tokens": 200,
                        "completion_tokens": 100,
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            ),
        ]
    )
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: next(responses))
    store = Store(tmp_path / "usage.sqlite")
    request_model(store, c, "AGENT", "task", 1, 0, {"model": c["AGENT_LLM_MODEL"]})
    usage = usage_for(store.db, "task")
    stats = token_summary([usage])
    assert stats["known_total_tokens"] == 1100
    assert stats["known_cached_input_tokens"] == 800
    assert stats["known_uncached_input_tokens"] == 200
    assert stats["known_reasoning_tokens"] == 0
    assert stats["total_tokens_complete_n"] == 0
    assert stats["total_tokens_known_requests"] == 1 and stats["request_attempts"] == 2
    assert stats["usage_missing_requests"] == stats["finish_length_requests"] == 1
    assert stats["cache_coverage"] == 0.5
    assert stats["cache_pair_input_tokens"] == 1000
    assert stats["cache_token_ratio"] == 0.8 and stats["cache_hit_request_ratio"] == 1
    assert (
        store.db.execute("SELECT error FROM requests WHERE status=?", ("failed",)).fetchone()[0]
        == "HTTP 429"
    )


def test_api_scheduler_concurrent_samples_preserve_tool_order_and_resume(
    data, config, tmp_path, monkeypatch
):
    import re
    from threading import Barrier
    import httpx
    from multigrain.infra.llm import api_runtime

    config.update(AGENT_MODEL_MODE="api", AGENT_MODEL_WORKERS="2", AGENT_MAX_MODEL_ROUNDS="2")
    config["_remote"] = {
        "stage": "AGENT",
        "base_url": "https://fake-concurrency.invalid/v1",
        "key": "fixture",
    }
    store = Store(tmp_path / "parallel.sqlite")
    plan = []
    for target in (0, 2):
        key = f"0:fine_only:{target}"
        plan.append(key)
        store.save_task(
            key,
            {
                "status": "pending",
                "repeat_id": 0,
                "target_id": target,
                "mode": "fine_only",
                "prediction": None,
                "active": None,
                "state": agent_context.make_sample_state(data, target, "fine_only", CLASSES, config),
            },
        )
    rendezvous = Barrier(2, timeout=6)

    def mock_relay(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fixture"
        history = json.loads(request.content)["messages"]
        target = int(re.search(r"^Target node F:(\d+)", history[1]["content"]).group(1))
        if len(history) == 2:
            rendezvous.wait()
            name = "search_neighbors"
            args = search(f"F:{target}")
            call_id = f"lookup_{target}"
        else:
            assert (
                history[-1]["role"] == "tool" and history[-1]["tool_call_id"] == f"lookup_{target}"
            )
            assert history[-2]["tool_calls"][0]["id"] == f"lookup_{target}"
            name = "predict"
            args = {"prediction": "a", "reason": "done"}
            call_id = f"submit_{target}"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": json.dumps(args)},
                                }
                            ]
                        }
                    }
                ]
            },
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(mock_relay), **kwargs),
    )
    schemas = {"fine_only": agent_protocol.tool_schemas(CLASSES, config, mode="fine_only")}
    with api_runtime(config, "AGENT") as runtime:
        experiment_runner.run_tasks(store, plan, data, runtime, CLASSES, schemas, one_token)
    assert list(store.task_statuses().values()) == ["submitted", "submitted"]
    assert store.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 4
    assert store.db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 4
    with api_runtime(config, "AGENT") as runtime:
        experiment_runner.run_tasks(store, plan, data, runtime, CLASSES, schemas, one_token)
    assert store.db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 4


def test_duplicate_runner_cannot_acquire_stage_lock(tmp_path):
    from multigrain.infra.concurrency import StageBusy, process_lock

    with process_lock(tmp_path):
        with pytest.raises(StageBusy, match="Another process"):
            with process_lock(tmp_path):
                pytest.fail("duplicate writer")


def test_lost_response_is_exported_as_unknown_even_after_retry(
    remote_config, tmp_path, monkeypatch
):
    import httpx
    from multigrain.infra.config import load_env
    from multigrain.infra.errors import RetryLater

    public, _ = remote_config
    c = load_env(public, model_stage="AGENT")
    c["AGENT_MAX_HTTP_ATTEMPTS"] = "1"

    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("response dropped")

    monkeypatch.setattr(httpx, "post", timeout)
    store = Store(tmp_path / "unknown.sqlite")
    with pytest.raises(RetryLater):
        request_model(store, c, "AGENT", "task", 1, 0, {"model": c["AGENT_LLM_MODEL"]})
    usage = usage_for(store.db, "task")
    assert usage["outcome_unknown"] == usage["usage_missing_requests"] == 1
    assert usage["total_tokens"] is None


def test_partial_usage_and_old_database_keep_independent_token_counts(tmp_path):
    from multigrain.infra.files import dumps
    from multigrain.infra.usage import normalize_usage

    raw = {"prompt_tokens": 12, "completion_tokens": 2, "prompt_cache_hit_tokens": 13}
    u = normalize_usage(raw)
    assert u["total_tokens"] == 14 and u["cached_input_tokens"] is None and u["issues"]
    assert normalize_usage({"prompt_cache_miss_tokens": 4})["uncached_input_tokens"] == 4
    assert normalize_usage({"total_tokens": 6})["total_tokens"] == 6
    store = Store(tmp_path / "old.sqlite")
    with store.tx() as db:
        db.execute(
            "INSERT INTO requests(id,owner,step,generation,status,payload,usage) "
            "VALUES('old','task',1,0,'response_saved','{}',?)",
            (dumps({"input_tokens": 5, "output_tokens": 2, "cost_cny": 0.5}),),
        )
    old = usage_for(store.db, "task")
    assert old["total_tokens"] == 7 and old["complete"]["total_tokens"]
    assert "cost_cny" not in old



def test_multi_schema_stays_stable_through_search_states(data, config):
    state = agent_context.make_sample_state(data, 0, "multi", CLASSES, config)
    schemas = agent_protocol.tool_schemas(CLASSES, config, mode="multi")
    assert agent_state.request_tools(data, state, config, schemas)[0] == schemas
    state["seen_coarse"].append(1)
    assert agent_state.request_tools(data, state, config, schemas)[0] == schemas
    state["community_sent"]["1"] = [2, 3]
    state["neighbor_sent"].update({"fine:0": [1], "coarse:0": [1, 2]})
    state["counts"].update(fine_center_queries=1, community_calls=1, graph_tool_calls=3)
    assert agent_state.request_tools(data, state, config, schemas)[0] == schemas
    state["counts"]["graph_tool_calls"] = 6
    tools, _ = agent_state.request_tools(data, state, config, schemas)
    assert names(tools) == ["predict"]


@pytest.mark.parametrize("expand_first", [False, True])
def test_multi_fine_budget_is_shared_across_calls_and_keeps_coarse_search(data, config, expand_first):
    config["AGENT_MULTI_MAX_FINE_QUERIES"] = "1"
    state, _ = pack(data, config, [call("search_neighbors", search("C:0"), id="initial")])
    state["counts"]["model_rounds"] += 1
    search_call = call("search_neighbors", {"search": [["F:0", 1], ["C:1", 2]], "reason": "Neighbors"})
    expansion = call("expand_community", {"search": [["C:0", 1], ["C:1", 1]], "reason": "Members"}, id="expand")
    batch = [expansion, search_call] if expand_first else [search_call, expansion]
    final, results = pack(data, config, batch, state)
    by_tool = {result["function"]: result["by_source"] for result in results}
    own, other = by_tool["expand_community"]
    fine, coarse = by_tool["search_neighbors"]
    assert own["status"] == "invalid_center"
    assert fine["status"] == ("fine_budget_exhausted" if expand_first else "ok")
    assert other["status"] == ("ok" if expand_first else "fine_budget_exhausted")
    assert coarse["executed"] and coarse["status"] == "ok"
    assert all(result["budget"] == 3 and result["fine_grained_budget"] == 0 for result in results)
    assert final["counts"]["graph_tool_calls"] == 3
    assert final["counts"]["fine_center_queries"] + final["counts"]["community_calls"] == 1
    assert final["counts"]["invalid_queries"] == final["counts"]["skipped_queries"] == 1
    final["counts"]["model_rounds"] += 1
    final, results = pack(data, config, [call("search_neighbors", search("C:2"), id="next_coarse")], final)
    assert results[0]["by_source"][0]["executed"]
    assert results[0]["budget"] == 2 and results[0]["fine_grained_budget"] == 0


@pytest.mark.parametrize("predict_fits", [True, False])
def test_capacity_selects_predict_only_or_reports_failure(data, config, tmp_path, monkeypatch, predict_fits):
    import httpx

    actual = []
    def counter(messages, tools, *, payload):
        assert tools == payload["tools"] and messages == payload["messages"]
        return 1 if predict_fits and names(tools) == ["predict"] else 100000

    def post(url, **kwargs):
        actual.append(kwargs["json"])
        return httpx.Response(200, json=native_response([call("predict", {"prediction": "a"})]))

    monkeypatch.setattr(httpx, "post", post)
    config.update(AGENT_LLM_BASE_URL="http://localhost/v1", AGENT_MAX_HTTP_ATTEMPTS="1")
    task = sample(data, config, "fine_only")
    store = Store(tmp_path / "small.sqlite")
    agent_loop.handle_round(store, "t", task, data, config, CLASSES, agent_protocol.tool_schemas(CLASSES, mode="fine_only"), counter)
    if predict_fits:
        assert names(actual[0]["tools"]) == ["predict"]
        assert len(actual[0]["messages"]) == 2 and task["submit_trigger"] == "context_replan"
    else:
        assert not actual and task["status"] == "context_failure"


def test_long_valid_history_that_cannot_fit_rolls_back_to_predict_only(data, config, tmp_path, monkeypatch):
    import httpx

    calls = []
    def post(url, **kwargs):
        calls.append(kwargs["json"])
        decision = (
            call("search_neighbors", {"reason": "full reason " * 1000, **search("F:0")})
            if len(calls) == 1 else call("predict", {"prediction": "a", "reason": "Use the target text."})
        )
        return httpx.Response(200, json=native_response([decision]))

    def counter(history, *_args, **_kwargs):
        return 100000 if any(m["role"] == "assistant" for m in history) else 1

    monkeypatch.setattr(httpx, "post", post)
    config.update(AGENT_LLM_BASE_URL="http://localhost/v1")
    task = sample(data, config, "fine_only")
    original = copy.deepcopy(task["state"])
    store = Store(tmp_path / "long.sqlite")
    tools = agent_protocol.tool_schemas(CLASSES, mode="fine_only")
    agent_loop.handle_round(store, "t", task, data, config, CLASSES, tools, counter)
    assert task["state"]["messages"] == original["messages"] and task["state"]["counts"]["graph_tool_calls"] == 0
    assert task["state"]["force_submit_next"]
    agent_loop.handle_round(store, "t", task, data, config, CLASSES, tools, counter)
    assert names(calls[1]["tools"]) == ["predict"] and calls[1]["messages"] == original["messages"]
    assert task["status"] == "submitted"
    assert "full reason " * 1000 in store.db.execute(
        "SELECT response FROM requests WHERE step=1"
    ).fetchone()[0]


def test_saved_round_survives_failed_transaction_and_resumes_without_duplicate_cost(data, config, tmp_path, monkeypatch):
    import httpx

    called = []
    raw_args = '{ "reason" : "  exact  ", "search" : [["F:0", 1]] }'
    def post(url, **kwargs):
        called.append(kwargs["json"])
        return httpx.Response(200, json=native_response([
            dict(call("search_neighbors", {}, id="checkpoint"), arguments=raw_args),
        ]))

    monkeypatch.setattr(httpx, "post", post)
    config.update(AGENT_LLM_BASE_URL="http://localhost/v1")
    store = Store(tmp_path / "resume.sqlite")
    store.pin("agent_protocol", "v4-fixture")
    task = sample(data, config, "fine_only")
    schemas = agent_protocol.tool_schemas(CLASSES, mode="fine_only")
    saved = store.commit_step
    def fail_commit(key, task, event, **kwargs):
        with store.tx() as db:
            db.execute("INSERT INTO events VALUES (?,?)", ("uncommitted", "{}"))
            raise InterruptedError("simulated process stop after response persistence")

    monkeypatch.setattr(store, "commit_step", fail_commit)
    with pytest.raises(InterruptedError):
        agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
    monkeypatch.setattr(store, "commit_step", saved)
    assert store.db.execute("SELECT count(*) FROM events").fetchone()[0] == 0
    task = store.task("t")
    assert task["state"]["seen_fine"] == [0] and task["state"]["counts"]["graph_tool_calls"] == 0
    agent_loop.handle_round(store, "t", task, data, config, CLASSES, schemas, one_token)
    assert len(called) == 1 and usage_for(store.db, "t")["total_tokens"] == 15
    assert task["state"]["counts"]["graph_tool_calls"] == 1
    assert task["state"]["messages"][-2]["tool_calls"][0]["function"]["arguments"] == raw_args


def test_historical_target_only_is_read_only_and_new_mode_is_rejected(data, config, tmp_path):
    from multigrain.evaluation.evaluate import evaluate
    from multigrain.infra.errors import ConfigFailure
    from multigrain.infra.files import digest, write_json

    config.update(_base=str(tmp_path), EXPERIMENT_ROOT=".", EXPERIMENT_ID="legacy", AGENT_MODES="target_only")
    folder = tmp_path / "legacy"
    store = Store(folder / "experiment.sqlite")
    labels = {"classes": CLASSES, "targets": [{"fine_id": 0, "truth": "a"}]}
    store.pin("config", "old")
    store.pin("evaluation_input_sha256", digest(labels))
    store.pin("modes", ["target_only"])
    store.pin("repeat_ids", [0])
    store.save_task("0:target_only:0", {"status": "submitted", "mode": "target_only",
                    "repeat_id": 0, "target_id": 0, "prediction": "a", "evidence_ids": ["F:0"],
                    "state": {"first_seen_step": {"F:0": 0}}})
    write_json(folder / "evaluation_inputs.json", labels)
    write_json(folder / "manifest.json", {"algorithm": "legacy", "config_hash": "old",
               "evaluation_input_sha256": digest(labels)})
    seq = store.meta("commit_seq")
    with pytest.raises(ConfigFailure, match="Invalid Stage 2 modes"):
        experiment_runner.run(config)
    result = evaluate(folder, {})
    assert result["summary_rows"][0]["end_to_end_accuracy"] == 1
    assert result["summary_rows"][0]["cites_target_n"] == 1
    assert store.meta("commit_seq") == seq


@pytest.mark.parametrize("retrieval_mode", ["semantic", "semantic_ppr"])
def test_v40_mocked_http_end_to_end_and_exports(data, config, tmp_path, monkeypatch, retrieval_mode):
    import os
    from collections import Counter
    from contextlib import closing

    import httpx
    from multigrain.evaluation.evaluate import evaluate
    from multigrain.infra.errors import ConfigFailure
    from multigrain.infra.files import digest, ordered_json, read_json, write_json

    data["manifest_hash"] = "fixture-graph-artifact"
    config["AGENT_RETRIEVAL_MODE"] = retrieval_mode
    data["fine_texts"][0] = "Name: Packable Trail Bottle\nDescription: Keeps water cold.\nRemaining budget: literal source text."
    data["fine_texts"][1] = "Name: Insulated Mug\nDescription: Stainless steel."
    data["coarse_texts"][0] = "Outdoor drinkware\nLids, flasks and bottles."
    classes = [{"class_id": "a", "name": "Drinkware"}, {"class_id": "b", "name": "Apparel"}]
    rows = [
        {"fine_id": 0, "paper_id": "0", "truth": "a", "split": "train"},
        {"fine_id": 2, "paper_id": "2", "truth": "b", "split": "train"},
    ]
    sources = {"file_sha256": "fixture-labels", "classes_sha256": "fixture-classes"}
    plan = {"schema_version": 1, "dataset": "toy", "source_graph_sha256": "test",
            "label_source": sources, "split": "train", "paper_ids": ["0", "2"], "size": 2}
    write_json(tmp_path / "plan.json", plan)
    config.update(
        _base=str(tmp_path), _env=str(tmp_path / "experiment.env"),
        EXPERIMENT_ROOT="runs", EXPERIMENT_ID="mock_v40", DATASET="toy",
        AGENT_GRAPH_BUILD_DIR="unused_fixture_graph", AGENT_TARGET_PLAN="plan.json",
        AGENT_MODES="fine_only,coarse_only,multi", AGENT_REPEAT_IDS="0,1",
        AGENT_MODEL_MODE="api", AGENT_MODEL_WORKERS="1", AGENT_LLM_MODEL="<mock-backbone>",
        AGENT_MAX_MODEL_ROUNDS="2", AGENT_MAX_GRAPH_TOOL_CALLS="2",
        _remote_identity="fixture-deployment",
        _remote={"stage":"AGENT", "base_url":"https://v40.fixture.invalid/v1", "key":"synthetic-only"},
    )
    monkeypatch.setattr(runner, "load_search_data", lambda *_: data)
    monkeypatch.setattr(experiment_plan, "load_evaluation_labels", lambda *_: (classes, rows, sources))
    with pytest.raises(ConfigFailure, match="Verified cache isolation"):
        experiment_runner.run(config)
    assert not (tmp_path / "runs").exists()
    report = {"mechanism": "deepseek_user_id", "deployment_sha256": "fixture-deployment",
              "provider_evidence": "Synthetic verification fixture, no live backend.",
              "groups": [
                  {"a_namespace": f"fake_{i}_a", "b_namespace": f"fake_{i}_b",
                   "a_first_hit": 0, "a_repeat_hit": 100, "b_first_hit": 0, "b_repeat_hit": 100,
                   "a_first_miss": 100, "a_repeat_miss": 0, "b_first_miss": 100, "b_repeat_miss": 0}
                  for i in range(2)
              ]}
    config["AGENT_CACHE_ISOLATION_REPORT"] = "cache_fixture.json"
    write_json(tmp_path / "cache_fixture.json", dict(report, deployment_sha256="wrong"))
    with pytest.raises(ConfigFailure, match="does not verify"):
        experiment_runner.run(config)
    write_json(tmp_path / "cache_fixture.json", report)
    captured = []
    rollback = {}

    def relay(request):
        payload = json.loads(request.content)
        captured.append((request.content.decode(), payload))
        group = payload["user_id"]
        history = payload["messages"]
        assert request.url.host == "v40.fixture.invalid"
        assert all(k not in payload for k in ("truth", "label"))
        assert payload["thinking"] == {"type": "disabled"} and payload["tool_choice"] == "required"
        assert all(list(tool["function"]["parameters"]["properties"])[-1] == "reason" for tool in payload["tools"])
        number = len(captured)
        if "_probe_" in group:
            output = []
            for i, instruction in enumerate(history[-1]["content"].splitlines()):
                name = instruction.split()[1]
                args = json.loads(instruction.split("arguments: ", 1)[1])
                output.append(call(name, args, id=f"probe_{number}_{i}"))
            return httpx.Response(200, json=native_response(output))
        target = 0 if history[1]["content"].startswith("Target node F:0\n") else 2
        home = data["mapping"][target]
        if len(history) == 2:
            reason = "A neighbor may clarify the product category."
            center = f"C:{home}" if group.endswith(("coarse_only", "multi")) else f"F:{target}"
            decisions = [call("search_neighbors", {"reason": reason, **search(center)}, id=f"search_{number}")]
            if group.endswith("multi"):
                decisions.append(call("expand_community", {
                    "reason": "A member provides more specific evidence.",
                    "queries": [{"community": f"C:{home}", "k": 2}],
                }, id=f"expand_{number}"))
            return httpx.Response(200, json=native_response(decisions))
        assert names(payload["tools"]) == ["predict"]
        if group.endswith("multi") and target == 0 and not rollback:
            rejected = native_response([call("predict", {"prediction": "a", "reason": "Incomplete output."},
                                             id="truncated_action")], content="Truncated body")
            rejected["choices"][0]["finish_reason"] = "length"
            rollback.update(before=payload, rejected_response=rejected)
            return httpx.Response(200, json=rejected)
        if history[-1]["content"] == agent_prompts.RETRY_PROMPT:
            assert history == rollback["before"]["messages"] + [{"role": "user", "content": agent_prompts.RETRY_PROMPT}]
            rollback["retry_request"] = payload
        return httpx.Response(200, json=native_response([
            call("predict", {"reason": "The retrieved category supports this prediction.",
                             "prediction": "a" if target == 0 else "b"}, id=f"predict_{number}"),
        ]))

    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(relay), **kw))
    assert experiment_runner.run(config) == 0
    folder = tmp_path / "runs/mock_v40"
    manifest = read_json(folder / "manifest.json")
    assert manifest["retrieval"]["mode"] == retrieval_mode
    assert manifest["ppr_cache_scope"]["partition_by"] == ["retrieval_method", "experiment_mode", "repeat_id"]
    assert manifest["ppr_cache_scope"]["enabled"] == (retrieval_mode == "semantic_ppr")
    groups = manifest["mode_namespaces"]
    first = {}
    feedback = {}
    attempts_before_resume = len(captured)
    assert experiment_runner.run(config) == 0 and len(captured) == attempts_before_resume
    assert read_json(folder / "manifest.json")["mode_namespaces"] == groups
    assert len(set(groups.values())) == 3 and all(
        group.startswith("v40_") and group.endswith(mode) for mode, group in groups.items()
    )
    for wire, payload in captured:
        group = payload["user_id"]
        if group in groups.values():
            mode = next(key for key, value in groups.items() if value == group)
            if len(payload["messages"]) == 2:
                first.setdefault(mode, wire)
            else:
                feedback.setdefault(mode, [x for x in payload["messages"] if x["role"] == "tool"])
        else:
            assert group.startswith(manifest["probe_namespace_prefix"] + "_")
    assert set(first) == set(feedback) == set(agent_prompts.MODES)
    with closing(Store(folder / "experiment.sqlite", initialize=False).db) as db:
        tasks = [json.loads(r[0]) for r in db.execute("SELECT data FROM tasks")]
        assert Counter(t["mode"] for t in tasks) == dict.fromkeys(agent_prompts.MODES, 4)
        assert all(t["status"] == "submitted" and t["reason"] for t in tasks)
        assert all(t["state"]["counts"]["model_rounds"] == 2 for t in tasks)
        assert all(agent_prompts.RETRY_PROMPT not in json.dumps(t["state"]["messages"]) for t in tasks)
        assert all("truncated_action" not in json.dumps(t["state"]["messages"]) for t in tasks)
        assert db.execute("SELECT COUNT(*) FROM requests WHERE rejected=1").fetchone()[0] == 1
        failure = json.loads(db.execute("SELECT data FROM failures").fetchone()[0])
        assert failure["code"] == "OUTPUT_TRUNCATED"
        row = db.execute("SELECT id,payload,response,latency,usage FROM requests WHERE rejected=1").fetchone()
        assert row["id"] == failure["attempt_id"] and row["latency"] >= 0
        assert json.loads(row["usage"])["total_tokens"] == 15
        assert json.loads(row["response"]) == rollback["rejected_response"]
        rollback["audit"] = failure | {"usage": json.loads(row["usage"]), "latency_seconds": row["latency"]}
        rollback["committed_state_summary"] = {
            "search_budget_used": next(t for t in tasks if t["mode"] == "multi" and t["target_id"] == 0
                                       )["state"]["counts"]["graph_tool_calls"],
            "rejected_response_in_committed_history": False,
            "retry_prompt_in_committed_history": False,
        }
    result = evaluate(folder, {})
    assert len(result["paired_rows"]) == 6 and len(result["normalized_rows"]) == 12
    assert result["timing_schema_version"] == 1
    assert all(r["terminal"]["coverage"] == 1 and r["independent_run_seconds"] is None
               for r in result["tables"]["timing"])
    for row in result["normalized_rows"]:
        timing = row["timing"]
        assert timing["sample_active_seconds"] > 0
        assert sum(timing["phase_seconds"].values()) == pytest.approx(timing["sample_active_seconds"])
        assert timing["phase_seconds"]["api_request_seconds"] > 0
    timing_events = [json.loads(line) for line in (folder / "exports/timing.jsonl").read_text().splitlines()]
    assert sum(r["kind"] == "sample" for r in timing_events) == 12
    assert all(r["seconds"] is not None for r in timing_events)
    runs = [row for row in timing_events if row["kind"] == "session"]
    assert [r["resumed"] for r in runs] == [False, True]
    assert {r["ppr_cache_initial_state"] for r in runs} == {
        "cold" if retrieval_mode == "semantic_ppr" else "disabled"
    }

    assert all(r["status"] == "submitted" and r["reason"] for r in result["normalized_rows"])
    exported = [json.loads(line) for line in (folder / "exports/requests.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(exported) == len(captured)
    assert all("PPR rank" not in r["payload_ordered_json"] for r in exported)
    trajectory = [json.loads(line) for line in (folder / "exports/trajectory.jsonl")
                  .read_text(encoding="utf-8").splitlines()]
    traces = [trace for event in trajectory for trace in event.get("retrieval", [])]
    assert traces and {trace["retrieval_mode"] for trace in traces} == {retrieval_mode}
    assert any("ppr" in trace for trace in traces) == (retrieval_mode == "semantic_ppr")
    snapshots = {r["payload_ordered_json"] for r in exported}
    assert all(ordered_json({**json.loads(wire), "model": "<remote>"}) in snapshots for wire in first.values())
    assert manifest["evaluation_input_sha256"] == digest(read_json(folder / "evaluation_inputs.json"))
    write_json(tmp_path / "failed_cache_fixture.json", dict(
        report, status="failed", valid_for_formal_run=False,
    ))
    separate = dict(config, EXPERIMENT_ID="mock_v40_second", AGENT_REPEAT_IDS="0",
                    AGENT_CACHE_ISOLATION_REPORT="failed_cache_fixture.json")
    with pytest.raises(ConfigFailure, match="does not verify"):
        experiment_runner.run(separate)
    separate["AGENT_ALLOW_SHARED_CACHE"] = "true"
    assert experiment_runner.run(separate) == 0
    second_folder = tmp_path / "runs/mock_v40_second"
    second = read_json(second_folder / "manifest.json")
    assert second["probe_namespace_prefix"] != manifest["probe_namespace_prefix"]
    assert set(second["mode_namespaces"].values()).isdisjoint(groups.values())
    shared = second["cache_isolation"]
    assert shared["mechanism"] == "shared_cache" and shared["strict_isolation_verified"] is False
    assert shared["exploratory"] and shared["report_status"] == "failed"
    assert shared["unverified_report_sha256"] == digest(read_json(tmp_path / "failed_cache_fixture.json"))
    assert "verification_sha256" not in shared
    assert read_json(second_folder / "run_config.json")["cache_isolation"] == shared
    evaluate(second_folder, {})
    evaluation = next((second_folder / "evaluations").glob("*/*/eval_config.json"))
    assert read_json(evaluation)["cache_isolation"] == shared
    example_dir = os.environ.get("V40_ACCEPTANCE_OUTPUT")
    if example_dir and retrieval_mode == "semantic":
        out = Path(example_dir)
        out.mkdir(parents=True, exist_ok=True)
        for mode, wire in first.items():
            (out / f"{mode}_request.json").write_text(
                json.dumps(json.loads(wire), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
        for name, record in (("normal_tool_feedback", feedback), ("rollback", rollback)):
            (out / f"{name}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
