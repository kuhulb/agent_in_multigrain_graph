"""Typed public configuration and a compatibility adapter for historical env files."""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
import re
from urllib.parse import urlsplit
import warnings

import yaml

from multigrain.infra.config import load_env, load_remote_model
from multigrain.infra.config_keys import ENV_KEYS
from multigrain.infra.errors import ConfigFailure
from multigrain.infra.paths import PROJECT_ROOT, project_path
from multigrain.retrieval.settings import RetrievalSettings

REPOSITORY_ROOT = PROJECT_ROOT
DEFAULTS_PATH = REPOSITORY_ROOT / "configs/defaults.yaml"
MODES = {"fine_only", "coarse_only", "multi"}
OLD_METHODS = {"legacy": "semantic", "target_semantic": "semantic", "target_ppr": "semantic_ppr"}
RETIRED = {"MODEL_CONFIG_FILE", "AGENT_MAX_CENTER_QUERIES", "AGENT_MAX_DISTINCT_COMMUNITIES",
           "AGENT_SHOW_SIMILARITY", "API_KEYS_FILE"}
ID_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")


@dataclass
class DatasetConfig:
    name: str
    directory: str
    graph: str
    classes_file: str
    targets_file: str
    target_plan: str


@dataclass
class ExperimentPlanConfig:
    run_id: str
    modes: list[str]
    repeat_ids: list[int]
    mode_order: str
    seed: int
    target_split: str
    target_limit: int
    target_seed: int


@dataclass
class PPRConfig:
    restart_probability: float
    use_edge_weights: bool
    tolerance: float
    max_iterations: int


@dataclass
class RetrievalConfig:
    method: str
    semantic_weight: float
    normalization: str
    expose_structural_scores_to_agent: bool
    ppr: PPRConfig

    @property
    def structural_weight(self):
        return 1 - self.semantic_weight


@dataclass
class SearchConfig:
    schema_variant: str
    max_model_rounds: int
    max_search_calls_per_round: int
    max_graph_tool_calls: int
    multi_max_fine_queries: int
    min_k: int
    max_k: int
    suggested_k: int
    context_window_tokens: int
    context_safety_tokens: int


class UniqueMappingLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys instead of applying silent overrides."""

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ConfigFailure("YAML configuration keys must be strings")
            if key in result:
                raise ConfigFailure(f"Duplicate configuration key: {key}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def read_yaml(path):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            data = yaml.load(stream, Loader=UniqueMappingLoader)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        line = f" near line {mark.line + 1}" if mark is not None else ""
        raise ConfigFailure(f"Invalid YAML configuration{line}") from None
    if not isinstance(data, dict):
        raise ConfigFailure("A YAML configuration must contain a mapping")
    return data


def merge_checked(defaults, overlay, prefix=""):
    if not isinstance(overlay, dict):
        raise ConfigFailure(f"{prefix or 'configuration'} must be a mapping")
    result = deepcopy(defaults)
    for key, value in overlay.items():
        name = prefix + key
        if key not in defaults:
            raise ConfigFailure(f"Unknown configuration field: {name}")
        expected = defaults[key]
        if isinstance(expected, dict):
            result[key] = merge_checked(expected, value, name + ".")
            continue
        if name == "evaluation.limit":
            valid = value is None or (type(value) is int and value > 0)
        elif isinstance(expected, list):
            item_type = int if key == "repeat_ids" else str
            valid = isinstance(value, list) and all(type(v) is item_type for v in value)
        elif type(expected) is float:
            valid = type(value) in (int, float) and isfinite(value)
        else:
            valid = type(value) is type(expected)
        if not valid:
            raise ConfigFailure(f"Invalid type or value for {name}")
        result[key] = float(value) if type(expected) is float else deepcopy(value)
    return result


def field(tree, name):
    for key in name.split("."):
        tree = tree[key]
    return tree


def assign(tree, name, value):
    parts = name.split(".")
    group = tree
    for key in parts[:-1]:
        group = group.setdefault(key, {})
    group[parts[-1]] = value


def env_value(value):
    if value is None:
        return ""
    if type(value) is bool:
        return str(value).lower()
    if isinstance(value, list):
        return ",".join(map(str, value))
    if type(value) is float:
        return format(value, ".15g")
    return str(value)


def legacy_overlay(values, defaults):
    unknown = set(k for k in values if not k.startswith("_")) - set(ENV_KEYS.values()) - RETIRED
    if unknown:
        raise ConfigFailure("Unmapped legacy settings: " + ", ".join(sorted(unknown)))
    mapped = {}
    for name, key in ENV_KEYS.items():
        if key not in values:
            continue
        raw = values[key]
        expected = field(defaults, name)
        if raw == "" and type(expected) in (int, float, bool):
            continue
        try:
            if isinstance(expected, list):
                entries = [item.strip() for item in raw.split(",") if item.strip()]
                value = [int(item) for item in entries] if name.endswith("repeat_ids") else entries
            elif type(expected) is bool:
                value = {"true": True, "false": False}[raw]
            elif type(expected) in (int, float):
                value = type(expected)(raw)
            elif expected is None:
                value = int(raw) if raw else None
            else:
                value = raw
        except (ValueError, KeyError):
            raise ConfigFailure(f"Invalid legacy setting: {key}") from None
        if name == "retrieval.method":
            value = OLD_METHODS.get(value, value)
        assign(mapped, name, value)
    return mapped


@dataclass
class ExperimentConfig:
    dataset: DatasetConfig
    experiment: ExperimentPlanConfig
    retrieval: RetrievalConfig
    search: SearchConfig
    build: dict
    model: dict
    runtime: dict
    diagnostics: dict
    evaluation: dict
    base: Path
    source: Path
    legacy_run_id: str | None = None

    @classmethod
    def load(cls, path=None, *, overrides=None, project_root=None):
        base = Path(project_root).expanduser().resolve() if project_root else REPOSITORY_ROOT
        source = Path(path or DEFAULTS_PATH).expanduser()
        if not source.is_absolute() and not source.is_file():
            source = REPOSITORY_ROOT / source
        source = source.resolve(strict=True)
        if "private" in source.parts or source.name in {"remote_api.env", "api_keys.env"}:
            raise ConfigFailure("Choose a public experiment configuration")
        defaults = read_yaml(DEFAULTS_PATH)
        old_id = None
        if source.suffix in (".yaml", ".yml"):
            overlay = read_yaml(source)
        else:
            raw = load_env(source)
            old_id = raw.get("EXPERIMENT_ID", "")
            overlay = legacy_overlay(raw, defaults)
            base = source.parent
            warnings.warn(
                "Legacy env imported with V4.5 semantics. legacy/target_semantic → semantic; "
                "target_ppr → semantic_ppr. Inference requires a new run ID.",
                stacklevel=2,
            )
        tree = merge_checked(defaults, overlay)
        if overrides:
            tree = merge_checked(tree, overrides)
        config = cls._from_tree(tree, base, source, old_id)
        config.validate()
        return config

    @classmethod
    def _from_tree(cls, tree, base, source, old_id):
        tree = deepcopy(tree)
        tree["dataset"] = DatasetConfig(**tree["dataset"])
        tree["experiment"] = ExperimentPlanConfig(**tree["experiment"])
        tree["retrieval"]["ppr"] = PPRConfig(**tree["retrieval"]["ppr"])
        tree["retrieval"] = RetrievalConfig(**tree["retrieval"])
        tree["search"] = SearchConfig(**tree["search"])
        return cls(**tree, base=base, source=source, legacy_run_id=old_id)

    def snapshot(self):
        return {
            name: asdict(value) if name in ("dataset", "experiment", "retrieval", "search")
            else deepcopy(value)
            for name, value in vars(self).items()
            if name not in ("base", "source", "legacy_run_id")
        }

    def with_overrides(self, overrides):
        if not overrides:
            return replace(self)
        tree = merge_checked(self.snapshot(), overrides)
        config = self._from_tree(tree, self.base, self.source, self.legacy_run_id)
        config.validate()
        return config

    def validate(self):
        tree = merge_checked(read_yaml(DEFAULTS_PATH), self.snapshot())
        RetrievalSettings.from_config({var: env_value(field(tree, name)) for name, var in ENV_KEYS.items()})
        e, s = self.experiment, self.search
        if any(not ID_PATTERN.fullmatch(value) for value in (e.run_id, self.build["id"])):
            raise ConfigFailure("Run and build IDs must be plain path components")
        if not e.modes or not set(e.modes) <= MODES or len(e.modes) != len(set(e.modes)):
            raise ConfigFailure("experiment.modes must contain distinct supported modes")
        if not e.repeat_ids or len(e.repeat_ids) != len(set(e.repeat_ids)) or min(e.repeat_ids) < 0:
            raise ConfigFailure("experiment.repeat_ids must contain distinct nonnegative numbers")
        if e.target_split not in ("train", "val", "test") or e.target_limit < 1 or e.mode_order != "rotate":
            raise ConfigFailure("Invalid experiment target selection or mode order")
        if s.schema_variant not in ("prefix_items", "simplified"):
            raise ConfigFailure("Invalid search.schema_variant")
        if (min(s.max_model_rounds, s.max_search_calls_per_round, s.min_k, s.suggested_k) < 1
                or min(s.max_graph_tool_calls, s.multi_max_fine_queries) < 0 or s.max_k < s.min_k
                or not 0 <= s.context_safety_tokens < s.context_window_tokens):
            raise ConfigFailure("Invalid search budgets, k range or context window")
        emb = self.build["embedding"]
        if (self.build["coarsen_levels"] < 1 or min(emb["batch_size"], emb["chunk_rows"]) < 1
                or not 0 <= emb["overlap_tokens"] < emb["max_input_tokens"] or emb["max_input_tokens"] < 8):
            raise ConfigFailure("Invalid build or embedding budgets")
        for stage, model in self.model.items():
            if model["mode"] not in ("local", "api"):
                raise ConfigFailure(f"Invalid model.{stage}.mode")
            url = urlsplit(model["local_base_url"])
            if (url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "localhost", "::1")
                    or url.username or url.password or url.query or url.fragment):
                raise ConfigFailure(f"Only loopback URLs are valid in model.{stage}.local_base_url")
            if (min(model["workers"], model["max_output_tokens"], model["max_http_attempts"],
                    model["request_timeout_seconds"]) < 1 or not 0 <= model["temperature"] <= 2
                    or not 0 <= model.get("regenerate_temperature", 0) <= 2
                    or model["thinking_control"] not in
                    ("deepseek", "non_thinking_model", "reasoning_effort_none")):
                raise ConfigFailure(f"Invalid model budgets or thinking control in model.{stage}")
        if self.model["agent"]["enable_thinking"]:
            raise ConfigFailure("Stage 2 requires Thinking disabled")
        if s.context_window_tokens <= s.context_safety_tokens + self.model["agent"]["max_output_tokens"]:
            raise ConfigFailure("Agent output and safety tokens exceed the context budget")
        if (self.runtime["max_recovery_cycles_per_launch"] < 1 or self.runtime["retry_max_wait_seconds"] < 1
                or self.runtime["retry_cooldown_seconds"] < 0):
            raise ConfigFailure("Invalid runtime recovery settings")
        if (not set(self.evaluation["modes"]) <= MODES or any(x < 0 for x in self.evaluation["repeat_ids"])
                or any(len(v) != len(set(v)) for v in (self.evaluation["modes"], self.evaluation["repeat_ids"]))):
            raise ConfigFailure("Invalid evaluation mode or repeat selection")
        return self

    def path(self, value):
        return project_path(self.base, value)

    def engine(self, stage=None):
        self.validate()
        tree = self.snapshot()
        c = {var: env_value(field(tree, name)) for name, var in ENV_KEYS.items()}
        c.update(_base=str(self.base), _env=str(self.source), _public_snapshot=tree)
        if stage and c[f"{stage}_MODEL_MODE"] == "api":
            if self.legacy_run_id is not None:
                load_remote_model(c, stage)
            else:
                load_remote_model(c, stage, public_parameters=True, project_root=self.base)
        return c

    def show(self, *, advanced=False):
        tree = self.snapshot()
        if not advanced:
            tree = {key: tree[key] for key in ("dataset", "experiment", "retrieval", "search")}
            tree["retrieval"]["structural_weight"] = self.retrieval.structural_weight
        print(yaml.safe_dump(tree, allow_unicode=True, sort_keys=False).rstrip())
