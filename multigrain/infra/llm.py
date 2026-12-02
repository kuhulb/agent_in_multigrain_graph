"""Multigrain infra llm."""

from __future__ import annotations

from collections import deque
from threading import Condition
from urllib.parse import urlsplit
import contextlib
import json
import math
import time
import uuid

from multigrain.infra.concurrency import worker_count
from multigrain.infra.config import boolean, integer
from multigrain.infra.errors import ConfigFailure, ContextFailure, RetryLater
from multigrain.infra.files import dumps, ordered_json, redact
from multigrain.infra.timing import measured_request, phase
from multigrain.infra.usage import normalize_usage


class ApiRateLimiter:
    """Shared rolling quota and 429 cool-down for one model stage in this process."""

    def __init__(self, rpm=0, tpm=0):
        self.rpm, self.tpm = rpm, tpm
        self.history = deque()
        self.tokens = 0
        self.cooldown_until = 0.0
        self.condition = Condition()

    def acquire(self, tokens):
        if self.tpm and tokens > self.tpm:
            raise ConfigFailure("Estimated request size exceeds the configured minute token quota")
        with self.condition:
            while True:
                now = time.monotonic()
                while self.history and self.history[0][0] <= now - 60:
                    self.tokens -= self.history.popleft()[1]
                delay = self.cooldown_until - now
                if (self.rpm and len(self.history) >= self.rpm) or (
                    self.tpm and self.tokens + tokens > self.tpm
                ):
                    delay = max(delay, self.history[0][0] + 60 - now)
                if delay <= 0:
                    if self.rpm or self.tpm:
                        self.history.append((now, tokens))
                        self.tokens += tokens
                    return
                self.condition.wait(delay)

    def pause(self, seconds):
        with self.condition:
            self.cooldown_until = max(self.cooldown_until, time.monotonic() + seconds)
            self.condition.notify_all()


@contextlib.contextmanager
def api_runtime(c, prefix):
    if c.get(prefix + "_MODEL_MODE", "local") != "api":
        yield c
        return
    import httpx

    with httpx.Client(
        trust_env=False, limits=httpx.Limits(max_connections=worker_count(c, prefix))
    ) as client:
        yield dict(
            c,
            _http_client=client,
            _api_limiter=ApiRateLimiter(c.get("_api_rpm", 0), c.get("_api_tpm", 0)),
        )


def retry_delay(response, fallback, limit):
    from email.utils import parsedate_to_datetime

    value = response.headers.get("Retry-After")
    if value:
        try:
            seconds = float(value)
        except ValueError:
            try:
                seconds = parsedate_to_datetime(value).timestamp() - time.time()
            except (ValueError, TypeError, OverflowError):
                seconds = fallback
        if math.isfinite(seconds):
            return min(max(0, seconds), limit)
    return fallback


def model_connection(c, prefix):
    if c.get(prefix + "_MODEL_MODE", "local") == "api":
        remote = c.get("_remote", {})
        if remote.get("stage") != prefix:
            raise ConfigFailure(f"{prefix} private API profile was not loaded")
        return remote["base_url"], {"Authorization": "Bearer " + remote["key"]}
    return c[prefix + "_LLM_BASE_URL"].rstrip("/"), {}


def configure_agent_low_thinking(c):
    remote = c.get("_remote", {})
    if (
        c.get("AGENT_MODEL_MODE") != "api" or remote.get("stage") != "AGENT"
        or remote.get("adapter") != "deepseek" or c.get("AGENT_THINKING_CONTROL") != "deepseek"
        or c.get("_api_tool_choice") != "auto"
    ):
        raise ConfigFailure("Low Thinking requires the DeepSeek API adapter and auto tool choice")
    c["AGENT_ENABLE_THINKING"] = "true"
    c["AGENT_REASONING_EFFORT"] = "low"


def thinking_params(c, prefix):
    enabled = boolean(c, prefix + "_ENABLE_THINKING")
    control = c.get(prefix + "_THINKING_CONTROL", "chat_template")
    if control == "chat_template":
        return {"chat_template_kwargs": {"enable_thinking": enabled}}
    if control == "deepseek":
        params = {"thinking": {"type": "enabled" if enabled else "disabled"}}
        if prefix == "AGENT" and enabled and c.get("AGENT_REASONING_EFFORT") == "low":
            params["reasoning_effort"] = "low"
        return params
    if control == "non_thinking_model" and not enabled:
        return {}
    if control == "reasoning_effort_none" and not enabled:
        return {"reasoning_effort": "none"}
    raise ConfigFailure(f"Unsupported {prefix} thinking control")


def local_deployment(c, prefix):
    """Read and validate model metadata from a loopback service without making a completion."""
    import httpx

    base = c.get(prefix + "_LLM_BASE_URL", "").rstrip("/")
    url = urlsplit(base)
    if (url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "::1", "localhost")
            or url.username or url.password or url.query or url.fragment):
        raise ConfigFailure("Local model service requires a loopback URL")
    response = httpx.get(base + "/models", timeout=20, follow_redirects=False, trust_env=False)
    response.raise_for_status()
    try:
        model = next((row for row in response.json()["data"] if row["id"] == c[prefix + "_LLM_MODEL"]), None)
    except (ValueError, KeyError, TypeError):
        raise ConfigFailure("Local /models returned invalid deployment metadata") from None
    if model is None:
        raise ConfigFailure("Configured model is not served")
    if model.get("revision") and model["revision"] != c.get(prefix + "_MODEL_REVISION"):
        raise ConfigFailure("Model weight revision mismatch")
    if model.get("thinking") is True and not boolean(c, prefix + "_ENABLE_THINKING"):
        raise ConfigFailure("Thinking is enabled by deployment")
    if (prefix == "AGENT" and model.get("context_window") and model["context_window"]
            != integer(c, "AGENT_CONTEXT_WINDOW_TOKENS", minimum=1)):
        raise ConfigFailure("Declared context does not match deployment")
    return model


def verify_deployment(store, c, prefix):
    import httpx

    if c.get(prefix + "_MODEL_MODE", "local") == "api":
        model_connection(c, prefix)
        identity = {"mode": "api", "profile_sha256": c["_remote_identity"]}
        store.pin(prefix + "_deployment", identity)
        return identity
    model = c.get("_local_agent_model") if prefix == "AGENT" else None
    if model is None:
        for attempt in range(integer(c, prefix + "_MAX_HTTP_ATTEMPTS", 5, 1)):
            try:
                model = local_deployment(c, prefix)
                break
            except httpx.HTTPError as error:
                store.failure(owner="capability:" + prefix, code="DEPLOYMENT_UNAVAILABLE",
                              message=str(error), exposed=False)
                if attempt + 1 == integer(c, prefix + "_MAX_HTTP_ATTEMPTS", 5, 1):
                    raise RetryLater("Deployment metadata unavailable") from error
                time.sleep(min(2**attempt, integer(c, "RETRY_MAX_WAIT_SECONDS", 60, 1)))
    fields = ("id", "revision", "engine", "dtype", "thinking", "context_window")
    if prefix == "AGENT":
        fields += ("prefix_cache", "cache_isolation", "cache_slots")
    identity = {name: model.get(name) for name in fields}
    store.pin(prefix + "_deployment", identity)
    return identity


def request_model(store, c, prefix, owner, step, generation, payload):
    """Persist replayable request/response with private profile fields removed."""
    import httpx

    base, headers = model_connection(c, prefix)
    remote = bool(headers)
    safe_payload = redact({**payload, "model": "<remote>"} if remote else payload)
    ordered = prefix == "AGENT" and store.meta("agent_protocol") is not None
    serialized = ordered_json(safe_payload) if ordered else dumps(safe_payload)
    saved = store.db.execute(
        "SELECT * FROM requests WHERE owner=? AND step=? AND generation=? AND status='response_saved' AND rejected=0 ORDER BY rowid DESC LIMIT 1",
        (owner, step, generation),
    ).fetchone()
    if saved:
        if (saved["payload"] != serialized if ordered else json.loads(saved["payload"]) != safe_payload):
            raise ValueError("Saved request identity changed")
        raw = json.loads(saved["response"])
        check_thinking_response(c, prefix, raw)
        return raw, saved["id"]
    url = base + "/chat/completions"
    limiter = c.get("_api_limiter")
    reserve = len(dumps(payload).encode("utf-8")) + (payload.get("max_tokens") or 0)
    previous_attempts = store.db.execute(
        """SELECT count(*) FROM requests
           WHERE owner=? AND step=? AND generation=? AND status <> 'prepared'""",
        (owner, step, generation),
    ).fetchone()[0]
    for attempt in range(integer(c, prefix + "_MAX_HTTP_ATTEMPTS", 5, 1)):
        if limiter is not None:
            with phase("api_rate_limit_wait_seconds"):
                limiter.acquire(reserve)
        aid = uuid.uuid4().hex
        with store.tx() as db:
            fields = (aid, owner, step, generation, "prepared", serialized)
            if store.request_metadata:
                db.execute(
                    """INSERT INTO requests(id,owner,step,generation,status,payload,recovery_index,
                       transport_index) VALUES(?,?,?,?,?,?,?,?)""",
                    (*fields, c.get("_sample_recovery", 0), previous_attempts + attempt),
                )
            else:
                db.execute(
                    "INSERT INTO requests(id,owner,step,generation,status,payload) VALUES(?,?,?,?,?,?)",
                    fields,
                )
        with store.tx() as db:
            db.execute("UPDATE requests SET status='sent' WHERE id=?", (aid,))
        started = time.monotonic()
        wait = min(2**attempt, integer(c, "RETRY_MAX_WAIT_SECONDS", 60, 1))
        http_status = None
        try:
            client = c.get("_http_client")
            post = client.post if client is not None else httpx.post
            extra = {} if client is not None else {"trust_env": not remote}
            response = measured_request(
                store, owner, aid, step, generation, previous_attempts + attempt, post, url,
                json=payload,
                headers=headers,
                timeout=integer(c, prefix + "_REQUEST_TIMEOUT_SECONDS", 120, 1),
                follow_redirects=False,
                **extra,
            )
            if not response.is_success:
                diagnostic = {"http_status": response.status_code}
                try:
                    error_body = response.json()
                except ValueError:
                    error_body = None
                raw_usage = error_body.get("usage") if isinstance(error_body, dict) else None
                usage = normalize_usage(redact(raw_usage)) if raw_usage is not None else None
                if not remote:
                    diagnostic.update(
                        body=response.text,
                        request_id=response.headers.get("x-request-id"),
                        retry_after=response.headers.get("Retry-After"),
                    )
                with store.tx() as db:
                    db.execute(
                        "UPDATE requests SET response=?,usage=? WHERE id=?",
                        (dumps(redact(diagnostic)), dumps(usage) if usage is not None else None, aid),
                    )
            if response.status_code in (408, 429) or (
                response.status_code >= 500 and response.status_code not in (501, 505)
            ):
                http_status = response.status_code
                wait = retry_delay(response, wait, integer(c, "RETRY_MAX_WAIT_SECONDS", 60, 1))
                if limiter is not None and http_status == 429:
                    limiter.pause(wait)
                detail = "" if remote else ": " + response.text[:300]
                raise httpx.TransportError(f"Temporary HTTP {response.status_code}{detail}")
            if not response.is_success:
                detail = "" if remote else ": " + response.text[:500]
                if response.status_code in (400, 413):
                    try:
                        provider_error = response.json().get("error", {})
                        code = (
                            provider_error.get("code") if isinstance(provider_error, dict) else None
                        )
                    except (ValueError, AttributeError):
                        code = None
                    if response.status_code == 413 or code in (
                        "context_length_exceeded",
                        "max_context_length_exceeded",
                    ):
                        raise ContextFailure("Provider rejected the request size")
                raise ConfigFailure(f"Chat Completions HTTP {response.status_code}{detail}")
            try:
                raw = response.json()
            except ValueError:
                if not ordered:
                    raise
                raw = {"malformed_response_body": response.text}
            if remote and isinstance(raw, dict):
                if "model" in raw:
                    raw["model"] = "<remote>"
                raw.pop("deployment", None)
            raw = redact(raw)
            usage = normalize_usage(raw.get("usage") if isinstance(raw, dict) else None)
            with store.tx() as db:
                db.execute(
                    "UPDATE requests SET status='response_saved',response=?,usage=?,latency=? WHERE id=?",
                    (ordered_json(raw) if ordered else dumps(raw), dumps(usage), time.monotonic() - started, aid),
                )
            if usage["issues"]:
                store.failure(
                    owner=owner,
                    attempt_id=aid,
                    code="USAGE_INVALID",
                    message="; ".join(usage["issues"]),
                    exposed=False,
                )
            check_thinking_response(c, prefix, raw)
            return raw, aid
        except (httpx.HTTPError, ValueError, ConfigFailure) as e:
            attempt_status = (
                "outcome_unknown"
                if isinstance(e, (httpx.ReadTimeout, httpx.WriteTimeout, httpx.RemoteProtocolError))
                else "failed"
            )
            error_message = (
                f"HTTP {http_status}"
                if remote and http_status
                else (
                    type(e).__name__
                    if remote and isinstance(e, httpx.RequestError)
                    else redact(str(e))
                )
            )
            with store.tx() as db:
                db.execute(
                    "UPDATE requests SET status=?,error=?,latency=? WHERE id=?",
                    (attempt_status, error_message, time.monotonic() - started, aid),
                )
            store.failure(
                owner=owner,
                step_id=step,
                generation_index=generation,
                attempt_id=aid,
                code="RATE_LIMITED" if http_status == 429 else type(e).__name__,
                message=error_message,
                exposed=False,
            )
            if isinstance(e, ConfigFailure):
                raise
            if attempt + 1 < integer(c, prefix + "_MAX_HTTP_ATTEMPTS", 5, 1):
                with phase("api_retry_wait_seconds"):
                    time.sleep(max(0, wait))
    raise RetryLater(f"{owner}: request cycle exhausted")


def check_thinking_response(c, prefix, raw):
    if c.get("_remote", {}).get("stage") != prefix or boolean(c, prefix + "_ENABLE_THINKING"):
        return
    if not isinstance(raw, dict):
        return
    choices = raw.get("choices")
    reasoning = isinstance(choices, list) and any(
        isinstance(choice, dict) and isinstance(choice.get("message"), dict)
        and choice["message"].get("reasoning_content")
        for choice in choices
    )
    usage = raw.get("usage")
    details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
    reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if reasoning or reasoning_tokens:
        raise ConfigFailure(
            "Relay returned reasoning while thinking is disabled; check the private model and control setting"
        )
