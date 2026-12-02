"""Workspace, deployment and PPR group regression cases."""

from pathlib import Path
from threading import Lock

import httpx
import pytest

from multigrain.experiment import runner
from multigrain.infra.config import config_path
from multigrain.infra.errors import ConfigFailure
from multigrain.infra.paths import project_path
from multigrain.infra.storage import Store
from scripts.serve_model import reusable_prefix


def test_legacy_absolute_and_relative_paths_with_moved_and_active_sources(tmp_path):
    graph = tmp_path / "workspace/graphs/demo"
    graph.mkdir(parents=True)
    historical = tmp_path / "workspace/experiments/history"
    historical.mkdir(parents=True)
    assert project_path(tmp_path, "graph_builds/demo") == graph
    assert config_path({"_base": str(tmp_path)}, "MISSING", str(tmp_path / "experiments/history")) == historical
    assert project_path(tmp_path, "reports/future") == tmp_path / "workspace/reports/future"
    assert project_path(tmp_path, "/mnt/other/data") == Path("/mnt/other/data")
    # Partial migration preserves an active concrete original; new paths can also read it.
    old_run = tmp_path / "run/active.pid"
    old_run.parent.mkdir()
    old_run.touch()
    assert project_path(tmp_path, "run/active.pid") == old_run
    assert project_path(tmp_path, "workspace/runtime/run/active.pid") == old_run


def test_local_deployment_is_validated_without_remote_profile(monkeypatch):
    model = dict(id="fixture", revision="model-v1", context_window=8192, thinking=False,
                 prefix_cache=True, cache_isolation="user_id", cache_slots=1)
    endpoint = "http://127.0.0.1:18082/v1/models"
    def get(url, **options):
        assert url == endpoint and not options["trust_env"]
        return httpx.Response(200, json={"data": [model]}, request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "get", get)
    c = {"AGENT_MODEL_MODE": "local", "AGENT_LLM_MODEL": "fixture",
         "AGENT_LLM_BASE_URL": endpoint.removesuffix("/models"),
         "AGENT_MODEL_REVISION": "model-v1", "AGENT_CONTEXT_WINDOW_TOKENS": "8192"}
    assert runner.cache_isolation(c)["mechanism"] == "local_user_id"
    model["cache_isolation"] = "shared"
    with pytest.raises(ConfigFailure, match="has not declared KV cache isolation"):
        runner.cache_isolation(c)
    model.pop("prefix_cache")
    with pytest.raises(ConfigFailure, match="has not declared KV cache isolation"):
        runner.cache_isolation(c)
    model["prefix_cache"] = False
    assert runner.cache_isolation(c)["mechanism"] == "local_cache_disabled"
    with pytest.raises(ConfigFailure, match="weight revision"):
        runner.cache_isolation({**c, "AGENT_MODEL_REVISION": "wrong"})
    with pytest.raises(ConfigFailure, match="loopback"):
        runner.cache_isolation({**c, "AGENT_LLM_BASE_URL": "https://fixture.invalid/v1"})


def test_local_service_only_reuses_prefix_for_same_namespace():
    ids = [1, 2, 3, 4]
    assert reusable_prefix(ids, ids, "group-a", "group-a") == 3
    assert reusable_prefix(ids, ids, "group-a", "group-b") == 0
    assert reusable_prefix(ids, ids, "group-a", None) == 0


def test_ppr_workers_share_only_within_mode_repeat_and_retrieval_method(tmp_path, monkeypatch):
    store = Store(tmp_path / "experiment.sqlite")
    keys = ["0:coarse_only:0", "0:coarse_only:1", "0:multi:0", "0:multi:1",
            "1:coarse_only:0", "0:fine_only:0"]
    state = {}
    for key in keys:
        repeat, mode, target = key.split(":")
        state[key] = {"status": "pending", "repeat_id": int(repeat), "mode": mode, "target_id": int(target)}
        store.save_task(key, state[key])
    graph = {"manifest_hash": "fixture", "mapping": [0, 0], "fine_adj": [[1], [0]],
             "coarse_adj": [{1: 1}, {0: 1}]}
    observed = {}
    lock = Lock()
    def sample(connection, key, data, c, classes, tools, counter, *, retrieval):
        task = connection.task(key)
        level = "fine" if task["mode"] == "fine_only" else "coarse"
        trace = {}
        retrieval.rank(0, level, ("search_neighbors", "fixture"), [1], lambda _: 1.0, trace)
        with lock:
            observed[key] = (retrieval.cache, trace.get("ppr", {}).get("cache_status"))
        connection.save_task(key, {**task, "status": "submitted"})
        return "submitted", None

    monkeypatch.setattr(runner, "run_sample_turns", sample)
    c = dict(AGENT_MODEL_MODE="api", AGENT_MODEL_WORKERS="4")
    schemas = {mode: [] for mode in ("fine_only", "coarse_only", "multi")}
    runner.run_tasks(store, keys, graph, c, [], schemas, None)
    a, b, c0, d, e, f = [observed[key] for key in keys]
    assert a[0] is b[0] and c0[0] is d[0]
    assert len({id(a[0]), id(c0[0]), id(e[0]), id(f[0])}) == 4
    assert sum(status == "miss" for _, status in observed.values()) == 4
    for key in keys:
        store.save_task(key, state[key])
    runner.run_tasks(store, keys, graph, c, [], schemas, None)
    assert observed[keys[0]][0] is not a[0]
    assert sum(status == "miss" for _, status in observed.values()) == 4
    for key in keys:
        store.save_task(key, state[key])
    runner.run_tasks(store, keys, graph, {**c, "AGENT_RETRIEVAL_MODE": "semantic"}, [], schemas, None)
    assert set(observed.values()) == {(None, None)}
