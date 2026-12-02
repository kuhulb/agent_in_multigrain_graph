"""Monotonic, exclusive timing within a worker and UTC boundaries for recovery."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import time
import uuid

SCHEMA_VERSION = 1
PHASES = (
    "api_request_seconds", "api_rate_limit_wait_seconds", "api_retry_wait_seconds",
    "tool_execution_seconds", "context_protocol_seconds", "storage_seconds", "other_local_seconds",
)
NANOSECONDS = 1_000_000_000
_active = ContextVar("multigrain_timing", default=None)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Interval:
    def __init__(self, *, clock=None, utc=None, started_ns=None, started_utc=None):
        self.clock = clock or time.perf_counter_ns
        self.utc = utc or utc_now
        self.started_ns = self.clock() if started_ns is None else started_ns
        self.started_utc = self.utc() if started_utc is None else started_utc
        self.elapsed = dict.fromkeys(PHASES, 0)
        self.current = "other_local_seconds"
        self.previous_ns = self.started_ns

    def switch(self, name):
        now = self.clock()
        self.elapsed[self.current] += now - self.previous_ns
        self.previous_ns, self.current = now, name

    def finish(self):
        self.switch(self.current)
        return {
            "seconds": (self.previous_ns - self.started_ns) / NANOSECONDS,
            "finished_utc": self.utc(),
            "phases": {key: ns / NANOSECONDS for key, ns in self.elapsed.items()},
        }


@contextmanager
def activate(interval):
    restore = _active.set(interval)
    try:
        yield interval
    finally:
        _active.reset(restore)


@contextmanager
def phase(name):
    active = _active.get()
    if active is None:
        yield
        return
    if name not in active.elapsed:
        raise ValueError(f"Unknown timing phase: {name}")
    previous = active.current
    active.switch(name)
    try:
        yield
    finally:
        active.switch(previous)


def timed(name):
    def decorate(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with phase(name):
                return func(*args, **kwargs)
        return wrapper
    return decorate


@contextmanager
def run_session(store, *, interval, modes, workers, capability_only):
    session = uuid.uuid4().hex
    interval.session_id = session
    data = {"session_id": session, "started_utc": interval.started_utc,
            "modes": list(modes), "workers": workers, "capability_only": capability_only,
            "status": "incomplete", "seconds": None}
    store.save_timing("session", session, None, data)
    with activate(interval):
        try:
            yield data
        except BaseException as error:
            data["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            raise
        else:
            if data["status"] == "incomplete":
                data["status"] = "finished"
        finally:
            data.update(interval.finish())
            store.save_timing("session", session, None, data)


@contextmanager
def sample_session(store, owner, *, interval, session, queue_ns):
    interval.session_id = session
    interval_id = uuid.uuid4().hex
    data = {
        "sample_interval_id": interval_id, "session_id": session,
        "started_utc": interval.started_utc, "status": "incomplete", "seconds": None,
        "queue_wait_seconds": max(0, interval.started_ns - queue_ns) / NANOSECONDS,
    }
    with activate(interval):
        store.save_timing("sample", interval_id, owner, data)
        # A crash before a committed business result leaves the begin record incomplete.
        yield data
        data.update(interval.finish())
        store.save_timing("sample", interval_id, owner, data)


def measured_request(store, owner, attempt_id, step, generation, attempt, post, *args, **kwargs):
    active = _active.get()
    if active is None:
        return post(*args, **kwargs)
    row = {
        "session_id": active.session_id, "step": step, "generation": generation,
        "transport_index": attempt, "started_utc": active.utc(),
        "finished_utc": None, "seconds": None, "outcome": "incomplete",
    }
    store.save_timing("request", attempt_id, owner, row)
    started = active.clock()
    try:
        with phase("api_request_seconds"):
            response = post(*args, **kwargs)
        row.update(outcome="http_response", http_status=response.status_code)
        return response
    except BaseException as error:
        row["outcome"] = type(error).__name__
        raise
    finally:
        row.update(seconds=(active.clock() - started) / NANOSECONDS, finished_utc=active.utc())
        store.save_timing("request", attempt_id, owner, row)
