"""Deterministic Stage 2 retrieval and persistence tests with no live model."""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from threading import Barrier, Lock

import networkx as nx
import numpy as np
import pytest

import multigrain.agent.context as agent_context
import multigrain.agent.loop as agent_loop
import multigrain.agent.protocol as agent_protocol
import multigrain.experiment.runner as experiment_runner
import multigrain.graph.artifacts as graph_artifacts
from multigrain.retrieval import cache as ppr_cache, ranking as ranker
import multigrain.retrieval.cache as retrieval_cache
import multigrain.retrieval.ppr as retrieval_ppr
import multigrain.retrieval.ranking as retrieval_ranking
import multigrain.retrieval.settings as retrieval_settings
import test_experiment
from multigrain.infra.errors import ConfigFailure
from multigrain.infra.storage import Store
from test_experiment import (
    CLASSES,
    call,
    native_response,
    one_token,
    refs,
    sample,
    search,
)


base_data = test_experiment.data
base_config = test_experiment.config


@pytest.fixture
def v45(base_data, base_config):
    data, config = base_data, base_config
    config["AGENT_RETRIEVAL_MODE"] = "semantic_ppr"
    config["EXPERIMENT_ID"] = "fixture"
    data["manifest_hash"] = "fixture-build"
    data["vectors"]["fine"] = np.array([
        [1, 0], [0, 1], [0.8, -0.6], [0.6, -0.8], [0.1, np.sqrt(0.99)], [0, -1],
    ], dtype=np.float32)
    data["vectors"]["coarse"] = np.array([[0, 1], [1, 0], [0, 1]], dtype=np.float32)
    data["coarse_adj"] = [{1: 2, 2: 7}, {0: 2, 2: 3}, {0: 7, 1: 3}]
    return data, config


def settings(config):
    return retrieval_settings.RetrievalSettings.from_config(config)


def execute(data, config, state, calls, *, retriever=None, counter=one_token):
    schemas = agent_protocol.tool_schemas(CLASSES, config, mode=state["mode"])
    trace = {}
    result_state, results = agent_context.pack_tool_batch(
        data, state, {}, calls, config, counter, schemas, retrieval=retriever, diagnostics=trace,
    )
    return result_state, results, list(trace.values())


def reference(adjacency, root, rho=0.15, weighted=False):
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(adjacency)))
    for node, neighbors in enumerate(adjacency):
        for target in neighbors:
            graph.add_edge(node, target, weight=neighbors[target] if weighted else 1)
    ppr = nx.pagerank(graph, alpha=1 - rho, personalization={root: 1}, dangling={root: 1},
                      nstart={root: 1}, tol=1e-13, max_iter=400)
    return list(ppr.values())


@pytest.mark.parametrize("value,key", [
    ("center", "MODE"), ("nan", "SEMANTIC_WEIGHT"), ("1.1", "SEMANTIC_WEIGHT"),
    ("minmax", "NORMALIZATION"), ("0", "PPR_RESTART_PROBABILITY"),
    ("inf", "PPR_RESTART_PROBABILITY"), ("NaN", "PPR_TOLERANCE"),
    ("0", "PPR_MAX_ITERATIONS"), ("1.5", "PPR_MAX_ITERATIONS"),
    ("yes", "PPR_USE_EDGE_WEIGHTS"), ("yes", "EXPOSE_STRUCTURAL_SCORES_TO_AGENT"),
])
def test_invalid_settings(value, key):
    with pytest.raises(ConfigFailure):
        settings({"AGENT_RETRIEVAL_" + key: value})


def test_settings_defaults_and_round_trip():
    default = settings({})
    assert default.mode == "semantic_ppr" and default.semantic_weight == 0.5
    assert default.normalization == "rank" and not default.expose_structural_scores_to_agent
    assert default.ppr == retrieval_settings.PPRSettings(0.15, False, 1e-8, 300)
    assert settings(default.env()) == default
    with pytest.raises(ConfigFailure, match="requires semantic_ppr"):
        settings({"AGENT_RETRIEVAL_MODE": "semantic",
                  "AGENT_RETRIEVAL_EXPOSE_STRUCTURAL_SCORES_TO_AGENT": "true"})


@pytest.mark.parametrize("scores,expected", [
    ([0.9, 0.8, 0.8, 0.1], [1, 0.5, 0.5, 0]),
    ([0, 0, 0], [0.5, 0.5, 0.5]),
    ([7], [0.5]),
    ([], []),
    ([1 + 2e-15, 1], [1, 0]),
])
def test_rank_normalization(scores, expected):
    np.testing.assert_array_equal(retrieval_ranking.rank_normalize(scores), expected)


@pytest.mark.parametrize("adjacency,root,weighted,rho", [
    ([[1, 2, 3], [0], [0], [0], []], 0, False, 0.15),
    ([[1, 2, 3], [0], [0], [0], []], 4, False, 0.15),
    ([[1], [1, 2], [], [1]], 0, False, 0.3),
    ([{1: 1, 2: 4}, {0: 1}, {0: 4}, {}], 0, True, 0.15),
    ([[], [], [0]], 2, False, 1),
])
def test_ppr_matches_reference(adjacency, root, weighted, rho):
    cache = retrieval_cache.PPRCache({"fine_adj": adjacency})
    options = retrieval_settings.PPRSettings(restart_probability=rho, use_edge_weights=weighted)
    vector, trace = cache.get("fine", root, options)
    np.testing.assert_allclose(vector, reference(adjacency, root, rho, weighted), atol=1e-8, rtol=0)
    assert vector.dtype == np.float64 and not vector.flags.writeable
    assert np.isfinite(vector).all() and (vector >= 0).all()
    assert vector.sum() == pytest.approx(1)
    assert trace["preprocess_seconds"] >= 0 and trace["compute_seconds"] >= 0
    assert trace["converged"] and trace["residual_l1"] <= options.tolerance
    if not adjacency[root]:
        assert vector[root] == 1
    if root == 0:
        assert vector[3] == 0 or adjacency[0] == [1, 2, 3]


@pytest.mark.parametrize("weight,expected,score_a,score_b", [
    (0.7, [0, 1, 2], 0.7, 0.65),
    (0.5, [1, 0, 2], 0.5, 0.75),
    (0.0, [1, 2, 0], 0.0, 1.0),
    (1.0, [0, 1, 2], 1.0, 0.5),
])
def test_fusion_endpoints_and_hand_calculation(weight, expected, score_a, score_b, monkeypatch):
    data = {"fine_adj": [[], [], []]}
    cache = retrieval_cache.PPRCache(data)
    info = {"iterations": 1, "residual_l1": 0.0}
    monkeypatch.setattr(cache, "get", lambda *_: (np.array([0.1, 0.6, 0.3]), info))
    retrieval = retrieval_ranking.Retrieval(data, retrieval_settings.RetrievalSettings(semantic_weight=weight), cache)
    order, scores = retrieval.rank(0, "fine", "source", [2, 0, 1], [0.9, 0.8, 0.4].__getitem__, {})
    assert order == expected
    assert scores[0]["fusion_score"] == pytest.approx(score_a)
    assert scores[1]["fusion_score"] == pytest.approx(score_b)


def test_fusion_ties_and_zero_structure(monkeypatch):
    data = {"fine_adj": [[], [], []]}
    cache = retrieval_cache.PPRCache(data)
    info = {"iterations": 1, "residual_l1": 0.0}
    monkeypatch.setattr(cache, "get", lambda *_: (np.array([0.0, 0.0, 1.0]), info))
    retrieval = retrieval_ranking.Retrieval(data, retrieval_settings.RetrievalSettings(semantic_weight=0.5), cache)
    order, _ = retrieval.rank(2, "fine", "a", [0, 2], [0.8, 0.8, 0.1].__getitem__, {})
    assert order == [0, 2]  # Fused tie falls back to semantic score.
    order, scores = retrieval.rank(2, "fine", "b", [1, 0], [0.8, 0.8, 0.1].__getitem__, {})
    assert order == [0, 1]
    assert all(s["structural_normalized"] == 0.5 for s in scores.values())
    order, _ = retrieval.rank(2, "fine", "c", [1, 0], [0.7, 0.8, 0.1].__getitem__, {})
    assert order == [1, 0]


def test_cache_isolation_and_task_retention(v45):
    data, config = v45
    cache = retrieval_cache.PPRCache(data, max_entries=1)
    options = settings(config).ppr
    first, trace = cache.get("fine", 0, options)
    assert trace["cache_status"] == "miss"
    again, trace = cache.get("fine", 0, options)
    assert again is first and trace["cache_status"] == "shared_hit"
    for level, seed, params in [
        ("coarse", 0, options),
        ("fine", 1, options),
        ("fine", 1, retrieval_settings.PPRSettings(restart_probability=0.3)),
        ("fine", 1, retrieval_settings.PPRSettings(tolerance=1e-10)),
        ("fine", 1, retrieval_settings.PPRSettings(max_iterations=200)),
        ("fine", 1, retrieval_settings.PPRSettings(use_edge_weights=True)),
    ]:
        _, trace = cache.get(level, seed, params)
        assert trace["cache_status"] == "miss"
    another = retrieval_cache.PPRCache({**data, "manifest_hash": "different", "fine_adj": [[]] * 6})
    changed, trace = another.get("fine", 0, options)
    assert changed[0] == 1 and first[0] < 1 and trace["cache_status"] == "miss"

    retrieval = retrieval_ranking.Retrieval(data, settings(config), cache)
    first_trace = {}
    retrieval.rank(0, "fine", "a", [1], lambda _: 0.0, first_trace)
    cache.get("fine", 1, options)
    second_trace = {}
    retrieval.rank(0, "fine", "b", [1], lambda _: 0.0, second_trace)
    assert first_trace["ppr"]["cache_status"] == "miss"
    assert second_trace["ppr"]["cache_status"] == "task_hit"


def test_concurrent_workers_compute_one_vector_per_key(v45, monkeypatch):
    data, config = v45
    cache = retrieval_cache.PPRCache(data)
    original = retrieval_ppr.personalized_pagerank
    lock = Lock()
    calls = []
    barrier = Barrier(8)

    def counted(*args):
        with lock:
            calls.append(args[2])
        return original(*args)

    monkeypatch.setattr(ppr_cache, "personalized_pagerank", counted)

    def query(_):
        barrier.wait(timeout=5)
        return cache.get("coarse", 0, settings(config).ppr)

    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(query, range(8)))
    assert calls == [0]
    assert all(result[0] is results[0][0] for result in results)
    assert [info["cache_status"] for _, info in results].count("miss") == 1


def test_target_semantics_across_centers_and_granularities(v45, monkeypatch):
    data, config = v45
    config["AGENT_RETRIEVAL_MODE"] = "semantic"
    config["AGENT_MULTI_MAX_FINE_QUERIES"] = "3"
    monkeypatch.setattr(ranker, "PPRCache", lambda *_: pytest.fail("semantic mode created PPR"))
    state = sample(data, config, rounds=1)["state"]
    state["coarse_search_attempted"] = True
    state["seen_fine"].extend([1, 3])
    state["seen_coarse"].append(1)
    state["first_seen_step"].update({"F:1": 0, "F:3": 0, "C:1": 0})
    data["fine_adj"][1] = [2, 4]
    calls = [
        call("search_neighbors", {"search": [["F:1", 2], ["F:3", 2], ["C:0", 1]], "reason": "test"}),
        call("expand_community", search("C:1", 2), id="next"),
    ]
    final, results, trace = execute(data, config, state, copy.deepcopy(calls))
    fine, moved, coarse, expansion = trace
    assert [r["ref"] for r in fine["returned"]] == ["F:2", "F:4"]
    assert fine["returned"][1]["semantic_raw"] == moved["returned"][1]["semantic_raw"]
    assert np.dot(data["vectors"]["fine"][1], data["vectors"]["fine"][4]) > np.dot(
        data["vectors"]["fine"][1], data["vectors"]["fine"][2],
    )
    assert refs(results[0]["by_source"][2]) == ["C:1"]
    assert coarse["returned"][0]["semantic_raw"] == 1.0
    assert np.dot(data["vectors"]["coarse"][0], data["vectors"]["coarse"][1]) == 0
    assert [r["ref"] for r in expansion["returned"]] == ["F:2", "F:3"]
    assert expansion["returned"][0]["semantic_raw"] == fine["returned"][0]["semantic_raw"]
    assert final["target_id"] == 0 and all("ppr" not in row for row in trace)
    ppr_config = {**config, "AGENT_RETRIEVAL_MODE": "semantic_ppr"}
    assert agent_protocol.tool_schemas(CLASSES, config, mode="multi") == agent_protocol.tool_schemas(
        CLASSES, ppr_config, mode="multi",
    )


def test_full_candidate_pool_ranked_before_k_and_each_center_keeps_k(v45):
    data, config = v45
    config["AGENT_RETRIEVAL_SEMANTIC_WEIGHT"] = "0.2"
    state = sample(data, config, rounds=1)["state"]
    state["coarse_search_attempted"] = True
    state["seen_fine"].append(1)
    state["first_seen_step"]["F:1"] = 0
    data["fine_adj"][1] = [2, 4]
    retriever = retrieval_ranking.Retrieval(data, settings(config))
    calls = [call("search_neighbors", {
        "search": [["F:1", 1], ["C:0", 10], ["C:0", 1], ["F:0", 0]], "reason": "test",
    })]
    final, results, trace = execute(data, config, state, calls, retriever=retriever)
    fine, coarse, dup, bad_k = results[0]["by_source"]
    assert refs(fine) == ["F:4"] and trace[0]["candidate_count"] == 2
    assert refs(coarse) == ["C:1", "C:2"] and [x["weight"] for x in coarse["items"]] == [2, 7]
    assert dup["status"] == "duplicate_source_query" and bad_k["status"] == "invalid_args"
    assert final["counts"]["graph_tool_calls"] == 2 and final["counts"]["returned_relations"] == 3
    assert trace[0]["ppr_restart_id"] == 0 and trace[1]["ppr_restart_id"] == 0
    assert trace[0]["returned"][0]["semantic_raw"] < 0.11
    assert fine["items"][0]["similarity_to_target"] == trace[0]["returned"][0]["semantic_raw"]
    assert "fusion_score" not in json.dumps(results) and "PPR rank" not in final["messages"][-1]["content"]
    assert "candidates" not in trace[0]

    # Reject F:1 in the next round; expansion from the coarse result can reuse its PPR.
    final["counts"]["model_rounds"] += 1
    final, results, trace = execute(data, config, final, [
        call("search_neighbors", search("F:1", 2)),
        call("expand_community", search("C:1", 5), id="expand"),
    ], retriever=retriever)
    fine_ppr = reference(data["fine_adj"], 0)
    assert refs(results[0]["by_source"][0]) == []
    assert results[0]["by_source"][0]["status"] == "duplicate_source_query"
    assert trace[0]["execution_attempts"] == 0
    assert trace[1]["granularity"] == "fine" and trace[1]["ppr_restart_id"] == 0
    assert {r["ref"] for r in trace[1]["returned"]} == {"F:2", "F:3"}
    for candidate in trace[1]["returned"]:
        node = int(candidate["ref"][2:])
        assert candidate["structural_raw"] == pytest.approx(fine_ppr[node], abs=1e-8)
    assert trace[1]["ppr"]["cache_status"] == "task_hit"
    assert final["counts"]["seen_relations"] == 0


def test_coarse_ppr_uses_home_not_moved_center_and_supports_coarse_weights(v45):
    data, config = v45
    config["AGENT_RETRIEVAL_PPR_USE_EDGE_WEIGHTS"] = "true"
    state = agent_context.make_sample_state(data, 2, "coarse_only", CLASSES, config)
    state["seen_coarse"].append(2)
    state["first_seen_step"]["C:2"] = 0
    _, _, (trace,) = execute(data, config, state, [call("search_neighbors", search("C:2", 10))])
    expected = reference(data["coarse_adj"], 1, weighted=True)
    assert trace["target_id"] == 2 and trace["ppr_restart_id"] == 1 and trace["granularity"] == "coarse"
    assert {r["ref"] for r in trace["returned"]} == {"C:0", "C:1"}
    for row in trace["returned"]:
        assert row["structural_raw"] == pytest.approx(expected[int(row["ref"][2:])], abs=1e-8)


def test_context_replay_keeps_first_ppr_cost_and_only_logs_delivered_prefix(v45):
    data, config = v45
    config["AGENT_RETRIEVAL_EXPOSE_STRUCTURAL_SCORES_TO_AGENT"] = "true"
    config["AGENT_RETRIEVAL_DEBUG_CANDIDATES"] = "true"
    state = sample(data, config, "coarse_only", rounds=1)["state"]

    def counter(history, *_args, **_kwargs):
        return 100000 if any(
            m["role"] == "tool" and data["coarse_texts"][2] in m["content"] for m in history
        ) else 1

    final, results, (trace,) = execute(data, config, state, [
        call("search_neighbors", search("C:0", 2)),
    ], counter=counter)
    row = results[0]["by_source"][0]
    assert row["status"] == "partial" and refs(row) == ["C:1"] and row["remaining"] == 0 and not row["has_more"]
    assert final["neighbor_sent"] == {"coarse:0": [1]}
    assert "PPR rank (0–1): 0.500" in final["messages"][-1]["content"]
    assert "Similarity to target: 1.000" in final["messages"][-1]["content"]
    assert row["items"][0]["structural_score"] == 0.5
    assert trace["ppr"]["cache_status"] == "miss" and trace["ppr"]["preprocess_seconds"] >= 0
    assert trace["new_count"] == trace["returned_count"] == 1
    assert [r["ref"] for r in trace["candidates"]] == ["C:1", "C:2"]
    assert [r["ref"] for r in trace["returned"]] == ["C:1"]


@pytest.mark.parametrize("mode,center,forbidden,levels", [
    ("fine_only", "F:0", "C:0", {"fine"}),
    ("coarse_only", "C:0", "F:0", {"coarse"}),
    ("multi", "C:0", "C:2", {"coarse", "fine"}),
])
def test_round_integration_obeys_permissions_and_allows_prediction(
    v45, mode, center, forbidden, levels, tmp_path, monkeypatch,
):
    data, config = v45
    store = Store(tmp_path / "experiment.sqlite")
    store.save_task("sample", sample(data, config, mode=mode))
    cache = retrieval_cache.PPRCache(data)
    retrieval = retrieval_ranking.Retrieval(data, settings(config), cache)
    responses = [[call("search_neighbors", {
        "search": [[center, 1], [forbidden, 1]], "reason": "find evidence",
    })]]
    if mode == "multi":
        responses.append([call("expand_community", search("C:1", 2), id="expand")])
    responses.append([call("predict", {"prediction": "a", "reason": "enough"}, id="decision")])
    pending = iter(responses)

    def respond(*args):
        payload = args[-1]
        for message in payload["messages"]:
            assert "fusion_score" not in (message.get("content") or "")
            assert "PPR rank" not in (message.get("content") or "")
        return native_response(next(pending)), "mock"

    monkeypatch.setattr(agent_loop, "request_model", respond)
    schemas = agent_protocol.tool_schemas(CLASSES, config, mode=mode)
    status, _ = agent_loop.run_sample_turns(
        store, "sample", data, config, CLASSES, schemas, one_token, retrieval=retrieval,
    )
    assert status == "submitted"
    events = [json.loads(row[0]) for row in store.db.execute("SELECT data FROM events ORDER BY rowid")]
    assert events[0]["results"][0]["by_source"][1]["status"] in {"mode_forbidden", "invalid_center"}
    assert events[-1]["retrieval"] == []
    assert {key[1] for key in cache.transitions} == levels
    assert {row["granularity"] for event in events for row in event["retrieval"]
            if "ppr" in row} == levels


def test_direct_prediction_and_empty_candidates_do_not_compute_ppr(v45, tmp_path, monkeypatch):
    data, config = v45
    data["fine_adj"][0] = []
    data["coarse_adj"][0] = {}
    retriever = retrieval_ranking.Retrieval(data, settings(config))
    state = sample(data, config, rounds=1)["state"]
    _, results, (trace,) = execute(data, config, state, [call("search_neighbors", search("F:0"))],
                                  retriever=retriever)
    assert results[0]["by_source"][0]["status"] == "empty"
    assert trace["candidate_count"] == 0 and "ppr" not in trace
    store = Store(tmp_path / "experiment.sqlite")
    task = sample(data, config)
    store.save_task("sample", task)
    prediction = call("predict", {"prediction": "a", "reason": "enough"})
    monkeypatch.setattr(agent_loop, "request_model", lambda *_: (native_response([prediction]), "mock"))
    agent_loop.handle_round(store, "sample", task, data, config, CLASSES,
                      agent_protocol.tool_schemas(CLASSES, config, mode="multi"), one_token, retrieval=retriever)
    assert store.task("sample")["status"] == "submitted"
    assert not retriever.cache.transitions


@pytest.mark.parametrize("failure", ["PPR_NON_CONVERGENCE", "PPR_INVALID_RESTART", "INVALID_EMBEDDING"])
def test_failure_is_persisted_without_semantic_fallback_or_graph_budget(
    v45, failure, tmp_path, monkeypatch,
):
    data, config = v45
    store = Store(tmp_path / "experiment.sqlite")
    task = sample(data, config)
    store.save_task("sample", task)
    if failure == "PPR_NON_CONVERGENCE":
        config["AGENT_RETRIEVAL_PPR_MAX_ITERATIONS"] = "1"
    elif failure == "PPR_INVALID_RESTART":
        data["mapping"] = []
    else:
        data["vectors"]["coarse"][1, 0] = np.nan
    request = call("search_neighbors", search("C:0", 2))
    monkeypatch.setattr(agent_loop, "request_model", lambda *_: (native_response([request]), "mock"))
    agent_loop.handle_round(store, "sample", task, data, config, CLASSES,
                      agent_protocol.tool_schemas(CLASSES, config, mode="multi"), one_token)
    saved = store.task("sample")
    assert saved["status"] == "data_failure" and saved["failure_code"] == failure
    assert saved["state"]["counts"]["graph_tool_calls"] == 0 and saved["active"] is None
    event = json.loads(store.db.execute("SELECT data FROM events").fetchone()[0])
    failure_row = json.loads(store.db.execute("SELECT data FROM failures").fetchone()[0])
    assert event["results"] == [] and event["event_status"] == "retrieval_failure"
    row = event["retrieval"][0]
    assert row["error_code"] == failure == failure_row["code"] and row["returned"] == []
    assert failure_row["exposed"] is False
    if failure == "PPR_NON_CONVERGENCE":
        assert not row["ppr"]["converged"] and row["ppr"]["iterations"] == 1
        assert row["ppr"]["residual_l1"] > 0


def test_later_ppr_failure_rolls_back_a_successful_fine_source(v45, tmp_path, monkeypatch):
    data, config = v45
    data["vectors"]["coarse"][1, 0] = np.nan
    task = sample(data, config)
    task["state"]["coarse_search_attempted"] = True
    store = Store(tmp_path / "experiment.sqlite")
    store.save_task("sample", task)
    request = call("search_neighbors", {"search": [["F:0", 1], ["C:0", 1]], "reason": "Test rollback"})
    monkeypatch.setattr(agent_loop, "request_model", lambda *_: (native_response([request]), "mock"))
    schemas = agent_protocol.tool_schemas(CLASSES, config, mode="multi")
    agent_loop.handle_round(store, "sample", task, data, config, CLASSES, schemas, one_token)
    saved = store.task("sample")
    assert saved["status"] == "data_failure" and saved["state"]["seen_fine"] == [0]
    event = json.loads(store.db.execute("SELECT data FROM events").fetchone()[0])
    assert [r["status"] for r in event["retrieval"]] == ["rolled_back", "retrieval_error"]
    assert event["retrieval"][0]["ppr"]["compute_seconds"] is not None
    assert event["remaining_before"] == event["remaining_after"]
    assert event["remaining_after"]["graph_tool_calls"] == 6
    assert event["remaining_after"]["fine_grained_queries"] == 3


@pytest.mark.parametrize("problem,error", [
    (None, None), ("zero", "Unnormalized"), ("nan", "Invalid coarse vector block"),
    ("dimension", "dimensions do not match"), ("missing", "Incomplete fine vectors"),
    ("revision", "model revision does not match"),
])
def test_ready_embedding_artifacts_require_shared_space(v45, tmp_path, problem, error):
    from multigrain.infra.files import file_hash
    from multigrain.version import VERSION

    data, _ = v45
    files = []

    def save(name, value):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        files.append(name)

    save("artifacts/raw_graph.json", data["raw"])
    save("artifacts/coarse_graph.json", data["coarse"])
    parts = []
    for level, vectors in data["vectors"].items():
        if (problem, level) == ("missing", "fine"):
            continue
        array = vectors.copy()
        if level == "coarse":
            if problem == "dimension":
                array = np.column_stack([array, np.zeros(len(array))])
            if problem == "zero":
                array[0] = 0
            if problem == "nan":
                array[0, 0] = np.nan
        path = f"embeddings/{level}.npy"
        (tmp_path / path).parent.mkdir(exist_ok=True)
        np.save(tmp_path / path, array, allow_pickle=False)
        files.append(path)
        parts.append({"kind": level, "path": path, "start": 0, "end": len(array),
                      "shape": list(array.shape)})
    save("embeddings/embedding_meta.json", {
        "files": parts, "model_revision": "other" if problem == "revision" else "fixture",
    })
    save("build_manifest.json", {
        "schema_version": VERSION, "status": "ready", "source_graph_sha256": "test",
        "model_settings": {"embedding_revision": "fixture"},
        "artifacts": [{"path": path, "sha256": file_hash(tmp_path / path)} for path in files],
    })
    if error is None:
        loaded = graph_artifacts.load_search_data(tmp_path)
        for level in ("fine", "coarse"):
            np.testing.assert_array_equal(loaded["vectors"][level], data["vectors"][level])
    else:
        with pytest.raises(ValueError, match=error):
            graph_artifacts.load_search_data(tmp_path)


def test_v45_run_rejects_existing_v41_id_before_writing(v45, tmp_path):
    from multigrain.infra.files import file_hash

    _, config = v45
    config.update(_base=str(tmp_path), EXPERIMENT_ROOT="runs", AGENT_MODEL_MODE="api",
                  _remote_identity="fixture", AGENT_ALLOW_SHARED_CACHE="true")
    folder = tmp_path / "runs" / config["EXPERIMENT_ID"]
    db = folder / "experiment.sqlite"
    store = Store(db)
    store.pin("config", "legacy-run-fingerprint")
    store.pin("agent_protocol", "multigrain-agent-v4.1")
    store.db.close()
    manifest = folder / "manifest.json"
    manifest.write_text('{"algorithm":"multigrain-agent-v4.1"}', encoding="utf-8")
    before = (file_hash(db), file_hash(manifest))
    with pytest.raises(ConfigFailure, match="Choose a new experiment ID"):
        experiment_runner.run(config)
    assert (file_hash(db), file_hash(manifest)) == before
    assert not (folder / "launches.jsonl").exists()


@pytest.mark.parametrize("seen", [[1, 3], [1, 2, 3, 4, 5]])
def test_strict_top_five_records_references_without_refilling(v45, seen):
    data, config = v45
    config["AGENT_RETRIEVAL_MODE"] = "semantic"
    data["fine_texts"].extend(["out-of-k 6", "out-of-k 7", "out-of-k 8"])
    scores = np.linspace(0.9, 0.2, 8)
    data["vectors"]["fine"] = np.column_stack([
        np.r_[1, scores], np.r_[0, np.sqrt(1 - scores * scores)],
    ])
    data["fine_adj"] = [[1, 2, 3, 3, 4, 5, 6, 7, 8]] + [[]] * 8
    data["mapping"].extend([0, 0, 0])
    state = sample(data, config, rounds=1)["state"]
    state["coarse_search_attempted"] = True
    state["seen_fine"].extend(seen)
    state["first_seen_step"].update({f"F:{n}": 0 for n in seen})
    final, results, (trace,) = execute(data, config, state,
                                      [call("search_neighbors", search("F:0", 5))])
    assert refs(results[0]["by_source"][0]) == [f"F:{n}" for n in range(1, 6)]
    assert [r["ref"] for r in results[0]["new_evidence"]] == [f"F:{n}" for n in range(1, 6) if n not in seen]
    assert trace["candidate_count"] == 8 and trace["selected_count"] == trace["returned_count"] == 5
    assert trace["seen_count"] == len(seen) and trace["new_count"] == 5 - len(seen)
    assert all(n not in final["seen_fine"] for n in (6, 7, 8))
    for k in (1, 5, 10):
        _, again, (duplicate,) = execute(data, config, final,
                                        [call("search_neighbors", search("f:0", k))])
        assert again[0]["by_source"][0]["status"] == "duplicate_source_query"
        assert not again[0]["new_evidence"] and duplicate["execution_attempts"] == 0


def test_equal_weight_two_candidate_reversal_uses_semantic_tiebreaker(monkeypatch):
    options = settings({})
    cache = retrieval_cache.PPRCache({"fine_adj": [[], []]})
    monkeypatch.setattr(cache, "get", lambda *_: (np.array([0.1, 0.9]), {"iterations": 1, "residual_l1": 0}))
    retrieval = retrieval_ranking.Retrieval({}, options, cache)
    order, scores = retrieval.rank(0, "fine", "source", [1, 0], [0.9, 0.1].__getitem__, {})
    assert order == [0, 1]
    assert [score["fusion_score"] for score in scores.values()] == [0.5, 0.5]


@pytest.mark.parametrize("mode", ["fine_only", "coarse_only", "multi"])
def test_modes_have_identical_schema_and_initial_evidence(v45, mode):
    data, config = v45
    semantic = {**config, "AGENT_RETRIEVAL_MODE": "semantic"}
    assert agent_protocol.tool_schemas(CLASSES, semantic, mode=mode) == agent_protocol.tool_schemas(CLASSES, config, mode=mode)
    assert sample(data, config, mode)["state"] == sample(data, semantic, mode)["state"]


def test_completed_source_is_restored_from_sqlite_and_other_operation_stays_available(v45, tmp_path):
    data, config = v45
    state = sample(data, config, rounds=1)["state"]
    final, _, _ = execute(data, config, state, [call("search_neighbors", search("C:0", 2))])
    path = tmp_path / "experiment.sqlite"
    store = Store(path)
    store.save_task("fixture", {"status": "running", "state": final})
    store.db.close()
    resumed_store = Store(path, initialize=False)
    recovered = resumed_store.task("fixture")["state"]
    resumed_store.db.close()
    recovered["counts"]["model_rounds"] += 1
    _, results, trace = execute(data, config, recovered, [
        call("search_neighbors", search("c:0", 9)),
        call("expand_community", search("C:1", 2), id="members"),
    ])
    assert results[0]["by_source"][0]["status"] == "duplicate_source_query"
    assert trace[0]["execution_attempts"] == 0
    assert results[1]["by_source"][0]["status"] == "ok"
    assert refs(results[1]["by_source"][0]) == ["F:2", "F:3"]
