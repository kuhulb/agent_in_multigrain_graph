"""Multigrain infra concurrency."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import wait
from pathlib import Path
import contextlib

from multigrain.infra.config import integer


@contextlib.contextmanager
def process_lock(folder):
    import fcntl

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".process.lock", "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise StageBusy(f"Another process owns {folder}") from e
        yield


class StageBusy(RuntimeError):
    pass


def worker_count(c, prefix):
    if c.get(prefix + "_MODEL_MODE", "local") != "api":
        return 1
    return integer(c, prefix + "_MODEL_WORKERS", 6, 1)


def bounded_jobs(executor, items, work, workers):
    """At most workers in flight. Yield results as they finish."""
    todo = iter(items)
    inflight = set()
    for _ in range(workers):
        try:
            item = next(todo)
        except StopIteration:
            break
        inflight.add(executor.submit(work, item))
    while inflight:
        done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
        for future in done:
            yield future.result()
            try:
                item = next(todo)
            except StopIteration:
                continue
            inflight.add(executor.submit(work, item))
