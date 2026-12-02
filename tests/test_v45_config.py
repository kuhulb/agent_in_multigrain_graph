"""V4.5 entry points share validated, public configuration."""

from pathlib import Path

import pytest
import yaml

from multigrain import api, cli
from multigrain.experiment import runner
from multigrain.infra import yaml_config
from multigrain.infra.errors import ConfigFailure


@pytest.mark.parametrize("invalid", [
    {"model": {"agent": {"api_key": "fixture"}}},
    {"retrieval": {"method": "target_ppr"}},
    {"retrieval": {"semantic_weight": 1.01}},
    {"retrieval": {"semantic_weight": True}},
    {"retrieval": {"ppr": {"restart_probability": 0.0}}},
    {"retrieval": {"ppr": {"max_iterations": 0}}},
    {"experiment": {"run_id": "../historical"}},
    {"experiment": {"modes": ["target_only"]}},
    {"search": {"min_k": 0}},
    {"search": {"min_k": 6, "max_k": 5}},
    {"model": {"agent": {"local_base_url": "https://fixture.invalid"}}},
])
def test_invalid_public_config_fails_before_model_loading(invalid, monkeypatch):
    monkeypatch.setattr(yaml_config, "load_remote_model", lambda *_a, **_kw: pytest.fail("loaded model"))
    with pytest.raises(ConfigFailure):
        api.load_config(overrides=invalid)


def test_typed_overrides_replace_lists_and_snapshot_includes_python_edits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = api.load_config("configs/cora.yaml", project_root=tmp_path)
    config.retrieval.semantic_weight = 0.25
    edited = config.with_overrides({"experiment": {"modes": ["multi"]}})
    assert edited.experiment.modes == ["multi"] and len(config.experiment.modes) == 3
    assert edited.retrieval.structural_weight == 0.75
    plan = edited.engine()
    assert plan["_public_snapshot"]["retrieval"]["semantic_weight"] == 0.25
    assert plan["AGENT_RETRIEVAL_SEMANTIC_WEIGHT"] == "0.25"
    assert plan["AGENT_GRAPH_BUILD_DIR"] == "workspace/graphs/cora_graph_v1"
    assert plan["_base"] == str(tmp_path)
    assert edited.with_overrides({"retrieval": {"semantic_weight": 1}}).retrieval.structural_weight == 0


def test_capability_and_regular_infer_dispatch_same_engine_config(tmp_path, monkeypatch):
    public = tmp_path / "test.yaml"
    public.write_text(yaml.safe_dump({"experiment": {"modes": ["multi"], "run_id": "fixture"}}))
    seen = []
    monkeypatch.setattr(runner, "run", lambda settings, **kw: seen.append((settings, kw)) or 0)
    cfg = api.load_config(public, project_root=tmp_path)
    assert api.run_experiment(cfg, authorize=True, capability_only=True).exit_code == 0
    assert cli.main(["infer", "--config", str(public), "--project-root", str(tmp_path), "--capability-only"]) == 0
    assert seen[0] == seen[1]
    assert seen[0][1] == {"capability_only": True}
    assert cli.main(["infer", "--config", str(public), "--target-plan", "plan.json", "--target-limit", "2"]) == 2


@pytest.mark.parametrize("old,new", [("legacy", "semantic"), ("target_semantic", "semantic"),
                                    ("target_ppr", "semantic_ppr")])
def test_legacy_env_migrates_using_new_id_without_mutating_file(tmp_path, old, new, monkeypatch):
    source = tmp_path / "experiment.env"
    content = f"EXPERIMENT_ID=v42_run\nAGENT_RETRIEVAL_MODE={old}\nAGENT_RETRIEVAL_SEMANTIC_WEIGHT=0.7\n"
    source.write_text(content)
    (tmp_path / "models.env").write_text("AGENT_MAX_OUTPUT_TOKENS=512\n")
    with pytest.warns(UserWarning, match="V4.5 semantics"):
        cfg = api.load_config(source)
    assert cfg.base == tmp_path
    assert cfg.retrieval.method == new and cfg.engine()["AGENT_MAX_OUTPUT_TOKENS"] == "512"
    with pytest.raises(ConfigFailure, match="new run ID"):
        api.run_experiment(cfg, authorize=True)
    captured = []
    monkeypatch.setattr(runner, "run", lambda engine, **_: captured.append(engine) or 0)
    result = api.run_experiment(cfg, overrides={"experiment": {"run_id": "v45_run"}}, authorize=True)
    assert result.exit_code == 0 and captured[0]["EXPERIMENT_ID"] == "v45_run"
    assert captured[0]["AGENT_RETRIEVAL_SEMANTIC_WEIGHT"] == "0.7"
    assert source.read_text() == content


def test_duplicate_yaml_keys_and_private_source_are_rejected(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text("retrieval:\n  method: semantic\n  method: semantic_ppr\n")
    with pytest.raises(ConfigFailure, match="Duplicate"):
        api.load_config(path)
    private = tmp_path / "private" / "remote_api.env"
    private.parent.mkdir()
    private.touch()
    with pytest.raises(ConfigFailure, match="public"):
        api.load_config(private)


def test_yaml_runtime_preserves_public_model_parameters(tmp_path, monkeypatch):
    from multigrain.infra.config import public_config

    private = tmp_path / "private"
    private.mkdir()
    config = private / "remote_api.env"
    config.write_text(
        "AGENT_API_BASE_URL=https://fixture.invalid/v1\nAGENT_API_KEY=fake-v45-key\n"
        "AGENT_API_MODEL=synthetic-test-model\nAGENT_API_MAX_OUTPUT_TOKENS=99\n"
        "AGENT_API_TEMPERATURE=1.2\nAGENT_API_CONTEXT_WINDOW_TOKENS=99\n"
    )
    config.chmod(0o600)
    cfg = api.load_config(project_root=tmp_path, overrides={"model": {"agent": {
        "mode": "api", "temperature": 0.4, "max_output_tokens": 320,
    }}})
    settings = cfg.engine("AGENT")
    assert settings["AGENT_MAX_OUTPUT_TOKENS"] == "320"
    assert settings["AGENT_TEMPERATURE"] == "0.4"
    assert settings["AGENT_CONTEXT_WINDOW_TOKENS"] == "8192"
    filtered = str(public_config(settings))
    assert all(name not in filtered for name in ("fake-v45-key", "synthetic-test-model", "fixture.invalid"))


def test_no_run_without_explicit_notebook_authorization(tmp_path):
    cfg = api.load_config(project_root=tmp_path)
    with pytest.raises(ConfigFailure, match="authorize"):
        api.build_graph(cfg)
    with pytest.raises(ConfigFailure, match="authorize"):
        api.run_experiment(cfg)
    assert not list(Path(tmp_path).iterdir())


def test_full_legacy_public_config_round_trips(tmp_path):
    from multigrain.infra.config_keys import ENV_KEYS
    cfg = api.load_config()
    flat = cfg.engine()
    source = tmp_path / "experiment.env"
    # Round-trip every public field, including empty paths, lists and false values.
    source.write_text("".join(f"{key}={flat[key]}\n" for key in ENV_KEYS.values()))
    with pytest.warns(UserWarning, match="V4.5 semantics"):
        migrated = api.load_config(source)
    assert migrated.snapshot() == cfg.snapshot()
