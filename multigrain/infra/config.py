"""Multigrain infra config."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit
import os
import time

from multigrain.infra.errors import ConfigFailure
from multigrain.infra.files import _SECRET_VALUES, digest, dumps, redact
from multigrain.infra.paths import PROJECT_ROOT, project_path
from multigrain.version import AGENT_ALGORITHM, ALGORITHM


REMOTE_API_PATH = PROJECT_ROOT / "workspace/private/remote_api.env"


def load_env(path, model_stage=None):
    from dotenv import dotenv_values

    path = Path(path).expanduser().resolve()
    if "private" in path.parts or path.name in {"api_keys.env", "remote_api.env"}:
        raise ValueError("Choose a public experiment configuration")
    values = dict(dotenv_values(path, interpolate=False))
    model_path = Path(values.get("MODEL_CONFIG_FILE") or "models.env").expanduser()
    if not model_path.is_absolute():
        model_path = path.parent / model_path
    model_path = model_path.resolve()
    if "private" in model_path.parts or model_path.name in {"api_keys.env", "remote_api.env"}:
        raise ValueError("Choose a public model configuration")
    if model_path.exists():
        models = dict(dotenv_values(model_path, interpolate=False))
        overlap = set(models) & set(values)
        if overlap:
            raise ValueError(
                "Duplicate settings between experiment.env and models.env: "
                + ",".join(sorted(overlap))
            )
        values.update(models)
    # Ignore the retired public credential path. It cannot redirect the private profile.
    values.pop("API_KEYS_FILE", None)
    if any(
        k.startswith(("AGENT_API_", "GRAPH_API_"))
        or k.endswith(("API_KEY", "API_ALLOWED_BASE_URL"))
        for k in values
    ):
        raise ValueError("Remote API settings are forbidden in public configuration")
    for prefix in ("GRAPH", "AGENT"):
        mode = values.get(prefix + "_MODEL_MODE", "local")
        if mode not in {"local", "api"}:
            raise ValueError(f"{prefix}_MODEL_MODE must be local or api")
        base = values.get(prefix + "_LLM_BASE_URL")
        if base:
            url = urlsplit(base)
            if (
                url.scheme not in {"http", "https"}
                or url.hostname not in {"localhost", "127.0.0.1", "::1"}
                or url.username
                or url.password
                or url.query
                or url.fragment
            ):
                raise ValueError(
                    "Remote destinations and credentials are forbidden in public local model URLs"
                )
    values["_base"] = str(path.parent)
    values["_env"] = str(path)
    values = {k: (v if v is not None else "") for k, v in values.items()}
    if model_stage and values.get(model_stage + "_MODEL_MODE", "local") == "api":
        load_remote_model(values, model_stage)
    return values


def load_remote_model(c, prefix, *, public_parameters=False, project_root=None):
    from dotenv import dotenv_values

    root = Path(project_root) if project_root else PROJECT_ROOT
    profile_path = project_path(root, "workspace/private/remote_api.env" if project_root else REMOTE_API_PATH)
    if not profile_path.is_file():
        raise ConfigFailure("Create workspace/private/remote_api.env from configs/remote_api.env.example")
    if profile_path.is_symlink() or profile_path.stat().st_mode & 0o077:
        raise ConfigFailure("Private API profile must be a regular private file (chmod 600)")
    profile = dict(dotenv_values(profile_path, interpolate=False))
    section = prefix + "_API_"
    private = {k[len(section) :]: v for k, v in profile.items() if k.startswith(section) and v}
    required = ["BASE_URL", "MODEL", "KEY"]
    if prefix == "AGENT" and not public_parameters:
        required.append("CONTEXT_WINDOW_TOKENS")
    for field in required:
        if field not in private:
            raise ConfigFailure(f"Missing {section}{field} in private/remote_api.env")
    try:
        url = urlsplit(private["BASE_URL"])
        _ = url.port
    except ValueError:
        raise ConfigFailure("Invalid HTTPS Base URL in private/remote_api.env") from None
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
        or url.path.rstrip("/").endswith("/chat/completions")
    ):
        raise ConfigFailure(
            "Remote API needs a clean HTTPS Base URL without the /chat/completions suffix"
        )
    adapter = private.get("ADAPTER", "deepseek")
    if adapter not in {"deepseek", "openai_compatible"}:
        raise ConfigFailure("Remote adapter must be deepseek or openai_compatible")
    choice = private.get("TOOL_CHOICE", "auto")
    if choice not in {"auto", "required"}:
        raise ConfigFailure("Remote tool choice must be auto or required")
    parameters = (
        {key.removeprefix(prefix + "_"): value for key, value in c.items() if key.startswith(prefix + "_")}
        if public_parameters else private
    )
    if parameters.get("ENABLE_THINKING", "false") not in {"true", "false"}:
        raise ConfigFailure("ENABLE_THINKING must be true or false")
    thinking = parameters.get("ENABLE_THINKING", "false") == "true"
    control = parameters.get(
        "THINKING_CONTROL", "deepseek" if adapter == "deepseek" else "non_thinking_model"
    )
    if control not in {"deepseek", "non_thinking_model", "reasoning_effort_none"}:
        raise ConfigFailure("Unsupported remote thinking control")
    if thinking and (adapter != "deepseek" or control != "deepseek" or choice != "auto"):
        raise ConfigFailure("Remote thinking requires the DeepSeek adapter and auto tool choice")
    _SECRET_VALUES.update(
        (private["KEY"], private["MODEL"], private["BASE_URL"].rstrip("/"), url.hostname)
    )
    c["_remote"] = {
        "stage": prefix,
        "adapter": adapter,
        "base_url": private["BASE_URL"].rstrip("/"),
        "key": private["KEY"],
    }
    c["_api_tool_choice"] = choice
    c["_api_rpm"] = integer(private, "RPM", 0)
    c["_api_tpm"] = integer(private, "TPM", 0)
    overrides = {
        "LLM_MODEL": "MODEL",
        "MODEL_REVISION": "REVISION",
        "MAX_OUTPUT_TOKENS": "MAX_OUTPUT_TOKENS",
        "TEMPERATURE": "TEMPERATURE",
        "REGENERATE_TEMPERATURE": "REGENERATE_TEMPERATURE",
        "REQUEST_TIMEOUT_SECONDS": "REQUEST_TIMEOUT_SECONDS",
        "MAX_HTTP_ATTEMPTS": "MAX_HTTP_ATTEMPTS",
    }
    if prefix == "AGENT":
        overrides.update(
            {
                "CONTEXT_WINDOW_TOKENS": "CONTEXT_WINDOW_TOKENS",
                "CONTEXT_SAFETY_TOKENS": "CONTEXT_SAFETY_TOKENS",
                "TOKENIZER_PATH": "TOKENIZER_PATH",
                "CHAT_TEMPLATE_FILE": "CHAT_TEMPLATE_FILE",
            }
        )
    defaults = {
        "MAX_OUTPUT_TOKENS": "2048" if prefix == "AGENT" else "220",
        "TEMPERATURE": "0" if prefix == "AGENT" else "0.2",
        "REGENERATE_TEMPERATURE": "0.2",
        "REQUEST_TIMEOUT_SECONDS": "240",
        "MAX_HTTP_ATTEMPTS": "5",
        "CONTEXT_SAFETY_TOKENS": "1024",
    }
    if public_parameters:
        overrides = {key: overrides[key] for key in ("LLM_MODEL", "MODEL_REVISION")}
    hidden = {
        prefix + "_" + name: private.get(field, defaults.get(field, ""))
        for name, field in overrides.items()
    }
    for field in ("TOKENIZER_PATH", "CHAT_TEMPLATE_FILE"):
        value = hidden.get(prefix + "_" + field)
        if value:
            path = Path(value).expanduser()
            if not path.is_absolute():
                profile_base = profile_path.parent.parent
                if profile_base == root / "workspace":
                    profile_base = root
                path = project_path(profile_base, path)
            hidden[prefix + "_" + field] = str(path)
            _SECRET_VALUES.add(str(path))
    if not public_parameters:
        hidden.update(
            {prefix + "_ENABLE_THINKING": str(thinking).lower(), prefix + "_THINKING_CONTROL": control}
        )
    c.update(hidden)
    c["_hidden_model_keys"] = set(hidden) | {prefix + "_LLM_BASE_URL"}
    c["_remote_identity"] = digest(
        {
            "protocol": "chat-completions-v1",
            "endpoint": c["_remote"]["base_url"],
            "adapter": adapter,
            "tool_choice": choice,
            "settings": {
                k: v
                for k, v in hidden.items()
                if not k.endswith(("TIMEOUT_SECONDS", "MAX_HTTP_ATTEMPTS"))
            },
        }
    )


def integer(c, key, default=None, minimum=0):
    value = c.get(key, "")
    if value == "":
        if default is None:
            raise ValueError(f"{key} is required")
        return default
    result = int(value)
    if str(result) != str(value).strip() or result < minimum:
        raise ValueError(f"Invalid {key}: {value}")
    return result


def boolean(c, key, default=False):
    value = c.get(key, str(default).lower())
    if value not in ("true", "false"):
        raise ValueError(f"{key}: expected true/false")
    return value == "true"


def csv_values(c, key, default=""):
    values = [s.strip() for s in c.get(key, default).split(",") if s.strip()]
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate {key}")
    return values


def config_path(c, key, default=""):
    value = c.get(key, "") or default
    if not value:
        raise ValueError(f"{key} is required")
    return project_path(c["_base"], value, project_root=c.get("_project_root"))


def stage_fingerprint(c, stage):
    # Runtime-only edits may repair a deployment without changing research conditions.
    runtime_suffixes = (
        "API_KEY",
        "API_ALLOWED_BASE_URL",
        "BASE_URL",
        "TIMEOUT_SECONDS",
        "MAX_HTTP_ATTEMPTS",
        "CONCURRENCY",
        "BATCH_SIZE",
        "WORKERS",
    )
    prefixes = ("GRAPH_", "EMBED_") if stage == "build" else ("AGENT_",)
    selected = {
        k: v
        for k, v in c.items()
        if k.startswith(prefixes)
        and not k.endswith(runtime_suffixes)
        and not (k.endswith("_MODEL_MODE") and v == "local")
        and not (k == "AGENT_TARGET_PLAN" and not v)
        and k not in {"AGENT_MAX_CENTER_QUERIES", "AGENT_MAX_DISTINCT_COMMUNITIES", "AGENT_SHOW_SIMILARITY"}
        and not (
            c.get("AGENT_TARGET_PLAN")
            and k in {"AGENT_TARGET_SPLIT", "AGENT_TARGET_LIMIT", "AGENT_TARGET_SEED"}
        )
        and k not in c.get("_hidden_model_keys", ())
    }
    if c.get("_remote", {}).get("stage") == ("GRAPH" if stage == "build" else "AGENT"):
        selected["remote_profile"] = c["_remote_identity"]
    for k in ("DATASET",) if stage == "build" else ():
        selected[k] = c.get(k, "")
    selected["algorithm"] = ALGORITHM if stage == "build" else AGENT_ALGORITHM
    return digest(selected)


def public_config(c):
    return redact(
        {
            k: v
            for k, v in c.items()
            if not k.startswith("_") and k not in c.get("_hidden_model_keys", ())
        }
    )


def record_launch(folder, c, stage):
    import sys

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    entry = {
        "stage": stage,
        "time": time.time(),
        "pid": os.getpid(),
        "python": sys.version,
        "config": public_config(c),
    }
    with open(folder / "launches.jsonl", "a", encoding="utf-8") as stream:
        stream.write(dumps(redact(entry)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
