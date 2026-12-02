"""Run checked-in notebook cells offline and validate detached run controls."""

import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from multigrain import api
from multigrain.experiment import control
from multigrain.infra.errors import ConfigFailure
from multigrain.infra.files import digest, file_hash
from multigrain.infra.storage import Store
import test_experiment as old_fixture

data = old_fixture.data
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project_fixture(data, tmp_path):
    graph = tmp_path / "workspace/graphs/cora_graph_v1"
    (graph / "artifacts").mkdir(parents=True)
    (graph / "embeddings").mkdir()
    parts, files = [], []
    for kind in ("raw", "coarse"):
        name = f"artifacts/{kind}_graph.json"
        (graph / name).write_text(json.dumps(data[kind]))
        files.append(name)
    for level, vectors in data["vectors"].items():
        name = f"embeddings/{level}.npy"
        array = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        np.save(graph / name, array, allow_pickle=False)
        parts.append({"kind": level, "path": name, "start": 0, "end": len(array), "shape": list(array.shape)})
        files.append(name)
    name = "embeddings/embedding_meta.json"
    (graph / name).write_text(json.dumps({"files": parts}))
    files.append(name)
    (graph / "build_manifest.json").write_text(json.dumps({
        "schema_version": 3, "status": "ready", "source_graph_sha256": "test",
        "artifacts": [{"path": name, "sha256": file_hash(graph / name)} for name in files],
    }))
    plan = tmp_path / "workspace/reports/v40_val_full/cora_val_full_plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text(json.dumps({"size": 1}))
    run = tmp_path / "workspace/experiments" / "fixture"
    store = Store(run / "experiment.sqlite")
    labels = {"targets": [{"fine_id": 0, "truth": "a"}],
              "classes": [{"class_id": "a", "name": "A"}]}
    store.pin("config", "fixture")
    store.pin("evaluation_input_sha256", digest(labels))
    store.pin("modes", ["fine_only"])
    store.pin("repeat_ids", [0])
    store.save_task("0:fine_only:0", {
        "repeat_id": 0, "mode": "fine_only", "target_id": 0, "status": "submitted", "prediction": "a",
        "evidence_ids": ["F:0"], "state": {"first_seen_step": {"F:0": 0}},
    })
    store.db.close()
    (run / "manifest.json").write_text(json.dumps({
        "config_hash": "fixture", "evaluation_input_sha256": digest(labels), "algorithm": "multigrain-agent-v4.2",
    }))
    (run / "evaluation_inputs.json").write_text(json.dumps(labels))
    return tmp_path


@pytest.mark.parametrize("file,expected", [
    ("01_build_graph.ipynb", "graph"), ("02_run_experiment.ipynb", "plan"),
    ("03_evaluate_results.ipynb", "result"), ("04_analyze_trajectories.ipynb", "trajectory"),
    ("05_analyze_retrieval.ipynb", "comparison"),
])
def test_notebook_code_cells_execute_safely_on_offline_fixture(
    project_fixture, monkeypatch, file, expected,
):
    path = ROOT / "notebooks" / file
    monkeypatch.chdir(path.parent)
    monkeypatch.setenv("MULTIGRAIN_PROJECT_ROOT", str(project_fixture))

    def prohibited(*_args, **_kwargs):
        pytest.fail("Notebook defaults started a model or build")

    import multigrain
    for name in ("build_graph", "run_experiment", "start_experiment", "stop_experiment"):
        monkeypatch.setattr(multigrain, name, prohibited)
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        source = "".join(cell["source"])
        exec(compile(source, str(path), "exec"), namespace)
        if "EXPERIMENT = None" in source:
            namespace["EXPERIMENT"] = "fixture"
    assert expected in namespace
    if expected == "plan":
        assert namespace[expected]["planned_samples_or_limit"] == 3
    if expected == "result":
        result = namespace[expected]
        assert result["tables"]["performance"][0]["accuracy"] == 1
        assert result["tables"]["timing"][0]["terminal"]["sample_end_to_end_seconds_mean"] is None
    if expected == "comparison":
        comparison = namespace[expected]
        assert comparison["comparable"] and comparison["jaccard"] == 1
        assert comparison["candidate_count"] == 1


def test_detached_launch_confirmation_lock_reconnect_stop_and_resume(tmp_path, monkeypatch):
    cfg = api.load_config(project_root=tmp_path, overrides={"experiment": {"run_id": "fixture"}})
    real_spawn = subprocess.Popen
    processes = []

    def spawn(args, **options):
        assert args[1:4] == ["-m", "multigrain", "infer"]
        assert options["start_new_session"]
        child = real_spawn([sys.executable, "-c", "import time; time.sleep(5)"], **options)
        processes.append(child)
        return child

    monkeypatch.setattr(control.subprocess, "Popen", spawn)
    with pytest.raises(ConfigFailure, match="Confirm"):
        api.start_experiment(cfg, confirm_run_id="wrong")
    try:
        record = api.start_experiment(cfg, confirm_run_id="fixture")
        assert Path(record["snapshot"]).is_file() and Path(record["log"]).is_file()
        assert api.experiment_status(cfg)["active"]
        with pytest.raises(ConfigFailure, match="already has an active"):
            api.start_experiment(cfg, confirm_run_id="fixture")
        assert api.stop_experiment(cfg, confirm_run_id="fixture")
        processes[0].wait(timeout=5)
        assert not api.experiment_status(cfg)["active"]
        folder = cfg.base / cfg.runtime["experiment_root"] / cfg.experiment.run_id
        Store(folder / "experiment.sqlite").db.close()
        with pytest.raises(ConfigFailure, match="resume"):
            api.start_experiment(cfg, confirm_run_id="fixture")
        resumed = api.start_experiment(cfg, confirm_run_id="fixture", resume=True)
        assert resumed["resume"] and len(processes) == 2
    finally:
        for child in processes:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
        time.sleep(0.001)


def test_offline_historical_query_without_version_is_explicitly_uncomparable(project_fixture):
    cfg = api.load_config("configs/cora.yaml", project_root=project_fixture)
    result = api.analyze_retrieval(cfg, history={"algorithm": "multigrain-agent-v4.2"})
    assert result["comparable"] is False


def test_explicit_build_with_different_config_preserves_existing_ready_artifact(project_fixture):
    cfg = api.load_config("configs/cora.yaml", project_root=project_fixture)
    folder = project_fixture / cfg.dataset.graph
    before = file_hash(folder / "build_manifest.json")
    with pytest.raises(ConfigFailure, match="new build ID"):
        api.build_graph(cfg, authorize=True)
    assert file_hash(folder / "build_manifest.json") == before
    assert not (folder / "build.sqlite").exists()
