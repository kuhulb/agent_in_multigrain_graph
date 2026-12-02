"""Validate actual timing boundaries without live requests or models."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from threading import Barrier
import time
from types import SimpleNamespace

import httpx
import pytest

from multigrain.evaluation.costs import read_timing, run_cost, sample_cost
from multigrain.infra import llm
from multigrain.infra.storage import Store
from multigrain.infra.timing import Interval, activate, phase, run_session, sample_session


class ManualClock:
    def __init__(self):
        self.now = 0
        self.origin = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def ns(self):
        return self.now

    def utc(self):
        return (self.origin + timedelta(microseconds=self.now / 1000)).isoformat()

    def step(self, seconds):
        self.now += round(seconds * 1e9)


def test_exclusive_nested_phases_exactly_cover_1_8_seconds():
    clock = ManualClock()
    interval = Interval(clock=clock.ns, utc=clock.utc)
    with activate(interval), phase("context_protocol_seconds"):
        clock.step(0.02)
        with phase("api_rate_limit_wait_seconds"):
            clock.step(0.5)
        with phase("api_request_seconds"):
            clock.step(1.0)
        with phase("tool_execution_seconds"):
            clock.step(0.3)
        with phase("storage_seconds"):
            clock.step(0.04)
        clock.step(0.01)
    clock.step(0.03)
    result = interval.finish()
    assert result["seconds"] == pytest.approx(1.90)
    assert result["phases"] == pytest.approx({
        "api_request_seconds": 1, "api_rate_limit_wait_seconds": 0.5, "api_retry_wait_seconds": 0,
        "tool_execution_seconds": 0.3, "context_protocol_seconds": 0.03, "storage_seconds": 0.04,
        "other_local_seconds": 0.03,
    })
    assert sum(result["phases"].values()) == pytest.approx(result["seconds"])


def test_failed_and_retried_http_attempts_are_measured_independently(tmp_path, monkeypatch):
    store = Store(tmp_path / "experiment.sqlite")
    store.enable_timing()
    clock = ManualClock()
    monkeypatch.setattr(llm, "time", SimpleNamespace(monotonic=lambda: clock.ns() / 1e9, sleep=clock.step))
    limiter = SimpleNamespace(acquire=lambda _: clock.step(0.5))
    attempts = []

    def post(*_args, **_kwargs):
        attempts.append(1)
        clock.step(1)
        if len(attempts) == 1:
            raise httpx.ReadTimeout("synthetic")
        return httpx.Response(200, json={"choices": [], "usage": {}})

    monkeypatch.setattr(httpx, "post", post)
    interval = Interval(clock=clock.ns, utc=clock.utc)
    c = {"AGENT_LLM_BASE_URL": "http://localhost/v1", "AGENT_MAX_HTTP_ATTEMPTS": "2",
         "_api_limiter": limiter}
    with sample_session(store, "task", interval=interval, session="run", queue_ns=0) as timing:
        llm.request_model(store, c, "AGENT", "task", 1, 0, {"model": "fixture"})
        timing["status"] = "submitted"
    records = [json.loads(row[0]) for row in store.db.execute(
        "SELECT data FROM timing WHERE kind='request' ORDER BY rowid"
    )]
    assert [row["outcome"] for row in records] == ["ReadTimeout", "http_response"]
    assert [row["seconds"] for row in records] == [1, 1]
    assert timing["phases"]["api_request_seconds"] == 2
    assert timing["phases"]["api_rate_limit_wait_seconds"] == 1
    assert timing["phases"]["api_retry_wait_seconds"] == 1
    assert timing["seconds"] == 4
    assert store.db.execute("SELECT COUNT(*) FROM requests WHERE status='outcome_unknown'").fetchone()[0] == 1


def test_sleep_wall_clock_includes_waiting_tools_and_commit(tmp_path):
    with closing(Store(tmp_path / "experiment.sqlite").db) as db:
        db.execute("CREATE TABLE fixture (value TEXT)")
        interval = Interval()
        with activate(interval):
            for name, seconds in (("api_rate_limit_wait_seconds", 0.025), ("api_request_seconds", 0.05),
                                  ("tool_execution_seconds", 0.02)):
                with phase(name):
                    time.sleep(seconds)
            with phase("storage_seconds"), db:
                db.execute("INSERT INTO fixture VALUES ('commit')")
                time.sleep(0.015)
        result = interval.finish()
        assert db.execute("SELECT value FROM fixture").fetchone()[0] == "commit"
    assert 0.105 <= result["seconds"] < 2
    assert result["phases"]["storage_seconds"] >= 0.014
    assert sum(result["phases"].values()) == pytest.approx(result["seconds"])


def test_simultaneous_workers_sum_to_more_than_run_wall_time(tmp_path):
    root_store = Store(tmp_path / "experiment.sqlite")
    root_store.enable_timing()
    ready = Barrier(2)
    enqueued = time.perf_counter_ns()

    def work(index, session):
        store = Store(root_store.path, initialize=False)
        with closing(store.db), sample_session(
            store, str(index), interval=Interval(), session=session, queue_ns=enqueued,
        ) as timing:
            ready.wait(5)
            with phase("api_request_seconds"):
                time.sleep(0.085)
            store.save_task(str(index), {"status": "submitted"})
            timing["status"] = "submitted"

    with run_session(root_store, interval=Interval(), modes=["fine_only", "multi"],
                     workers=2, capability_only=False) as run:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(work, index, run["session_id"]) for index in range(2)]
            for item in futures:
                item.result()
    sessions, samples = read_timing(root_store.db)
    assert len(samples) == 2 and run_cost(sessions)["run_wall_seconds"] > 0.075
    assert sum(intervals[0]["seconds"] for intervals in samples.values()) > run["seconds"]
    assert all(intervals[0]["queue_wait_seconds"] >= 0 for intervals in samples.values())
    assert sessions[0]["modes"] == ["fine_only", "multi"]


def test_crashed_interval_is_not_fabricated_or_double_counted_on_resume(tmp_path):
    store = Store(tmp_path / "experiment.sqlite")
    store.enable_timing()
    clock = ManualClock()
    with pytest.raises(RuntimeError):
        with sample_session(store, "task", interval=Interval(clock=clock.ns, utc=clock.utc),
                            session="one", queue_ns=0):
            clock.step(2)
            raise RuntimeError("crash before persistence")
    clock.step(6)
    with sample_session(store, "task", interval=Interval(clock=clock.ns, utc=clock.utc),
                        session="two", queue_ns=clock.ns()) as timing:
        clock.step(1)
        store.save_task("task", {"status": "submitted"})
        timing["status"] = "submitted"
    _, samples = read_timing(store.db)
    result = sample_cost(samples["task"], True)
    assert result["intervals_observed"] == 2
    assert result["known_sample_active_seconds"] == 1
    assert result["sample_elapsed_with_gaps_seconds"] == 9
    assert result["sample_active_seconds"] is result["sample_recovery_gap_seconds"] is None
    assert not result["timing_complete"]


def test_legacy_missing_timing_is_unknown(tmp_path):
    store = Store(tmp_path / "old.sqlite")
    sessions, samples = read_timing(store.db)
    assert run_cost(sessions)["run_wall_seconds"] is None
    old = sample_cost(samples.get("any", ()), True)
    assert old["sample_active_seconds"] is old["sample_end_to_end_seconds"] is None
    assert all(value is None for value in old["phase_seconds"].values())


def test_single_flight_wait_is_separate_from_lookup_and_not_double_counted(monkeypatch):
    from concurrent.futures import Future
    from threading import Event
    from multigrain.retrieval import cache as cache_module
    from multigrain.retrieval.settings import PPRSettings

    slow = Event()
    waiting = Event()
    release = Event()
    compute = cache_module.personalized_pagerank

    class ObservableFuture(Future):
        def result(self):
            waiting.set()
            return super().result(timeout=5)

    def compute_once(*args):
        slow.set()
        assert release.wait(5)
        return compute(*args)

    monkeypatch.setattr(cache_module, "Future", ObservableFuture)
    monkeypatch.setattr(cache_module, "personalized_pagerank", compute_once)
    cache = cache_module.PPRCache({"fine_adj": [[1], [0]]})
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(cache.get, "fine", 0, PPRSettings())
        assert slow.wait(5)
        second = executor.submit(cache.get, "fine", 0, PPRSettings())
        try:
            assert waiting.wait(5)
            time.sleep(0.02)
        finally:
            release.set()
        vector, missed = first.result()
        same, waited = second.result()
    assert vector is same and missed["compute_seconds"] >= 0.018
    assert waited["cache_status"] == "wait" and waited["shared_wait_seconds"] >= 0.018
    assert waited["compute_seconds"] is waited["preprocess_seconds"] is None
    assert waited["lookup_seconds"] < waited["shared_wait_seconds"]
