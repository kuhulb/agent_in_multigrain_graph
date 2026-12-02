"""Shared research operations for CLI and Python/Notebook callers."""

from dataclasses import dataclass
from pathlib import Path
import time

from multigrain.infra.errors import ConfigFailure, RetryLater
from multigrain.infra.files import read_json
from multigrain.infra.yaml_config import ExperimentConfig, ID_PATTERN


@dataclass(frozen=True)
class RunResult:
    folder: Path
    exit_code: int


def load_config(path=None, *, overrides=None, project_root=None):
    return ExperimentConfig.load(path, overrides=overrides, project_root=project_root)


def _config(config, overrides=None):
    if isinstance(config, ExperimentConfig):
        return config.with_overrides(overrides).validate()
    return load_config(config, overrides=overrides)


def preview_experiment(config=None):
    cfg = _config(config)
    plan = cfg.dataset.target_plan
    targets = read_json(cfg.base / plan)["size"] if plan else cfg.experiment.target_limit
    samples = targets * len(cfg.experiment.modes) * len(cfg.experiment.repeat_ids)
    # Upper estimate for a single launch from scratch. Each round can have one repair generation.
    attempts = cfg.model["agent"]["max_http_attempts"]
    retries = cfg.runtime["max_recovery_cycles_per_launch"]
    return {
        "run_id": cfg.experiment.run_id,
        "folder": str(cfg.base / cfg.runtime["experiment_root"] / cfg.experiment.run_id),
        "target_count_or_limit": targets, "modes": cfg.experiment.modes, "planned_samples_or_limit": samples,
        "estimated_http_attempt_ceiling": (
            samples * cfg.search.max_model_rounds * 2 + len(cfg.experiment.modes) * 2
        ) * attempts * retries,
    }


def build_graph(config=None, *, overrides=None, authorize=False):
    cfg = _config(config, overrides)
    if not authorize:
        raise ConfigFailure("Building requires explicit authorize=True")
    from multigrain.graph.build import build, build_with_recovery

    c = cfg.engine("GRAPH")
    return build_with_recovery(c, build)


def run_experiment(config=None, *, overrides=None, authorize=False, capability_only=False):
    cfg = _config(config, overrides)
    if not authorize:
        raise ConfigFailure("Inference requires explicit authorize=True")
    if cfg.legacy_run_id is not None and cfg.experiment.run_id == cfg.legacy_run_id:
        raise ConfigFailure("Choose a new run ID when importing legacy env settings")
    from multigrain.experiment.runner import run

    c = cfg.engine("AGENT")
    folder = cfg.base / cfg.runtime["experiment_root"] / cfg.experiment.run_id
    cycles = cfg.runtime["max_recovery_cycles_per_launch"]
    for cycle in range(cycles):
        try:
            return RunResult(folder, run(c, capability_only=capability_only))
        except RetryLater:
            if cycle + 1 < cycles:
                time.sleep(cfg.runtime["retry_cooldown_seconds"])
    return RunResult(folder, 2)


def experiment_folder(experiment=None, config=None):
    cfg = _config(config)
    value = experiment or cfg.evaluation["experiment_dir"]
    if value:
        path = Path(value).expanduser()
        if path.is_absolute() or len(path.parts) > 1 or (path / "manifest.json").is_file():
            return (cfg.base / path).resolve() if not path.is_absolute() else path.resolve()
        if not ID_PATTERN.fullmatch(str(value)):
            raise ConfigFailure("Invalid experiment ID")
    return (cfg.base / cfg.runtime["experiment_root"] / (value or cfg.experiment.run_id)).resolve()


def evaluate_experiment(experiment=None, *, config=None, **options):
    from multigrain.evaluation.evaluate import evaluate

    cfg = _config(config)
    selected = {
        key: cfg.evaluation[key] or None for key in ("limit", "modes", "repeat_ids")
    }
    selected.update(options)
    return evaluate(experiment_folder(experiment, cfg), selected)


def analyze_trajectories(experiment=None, *, config=None, **filters):
    from multigrain.evaluation.diagnostics import trajectories

    return trajectories(experiment_folder(experiment, config), **filters)


def analyze_retrieval(config=None, **query):
    from multigrain.evaluation.diagnostics import compare_retrieval

    return compare_retrieval(_config(config), **query)
