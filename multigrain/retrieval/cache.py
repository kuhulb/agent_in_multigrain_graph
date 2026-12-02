"""Multigrain retrieval cache."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from threading import Lock
from time import perf_counter

from multigrain.retrieval.ppr import RetrievalError, personalized_pagerank, transition_matrix


class PPRCache:
    """Run-scoped sparse matrices and a bounded cache shared across sample workers."""

    def __init__(self, data, *, max_entries=64):
        self.data = data
        # A fixture without a manifest is still isolated by its cache instance.
        self.graph = data.get("manifest_hash")
        self.max_entries = max_entries
        self.transitions = {}
        self.entries = OrderedDict()
        self.inflight = {}
        self.lock = Lock()

    def _transition(self, level, settings):
        key = (self.graph, level, settings.use_edge_weights)
        with self.lock:
            if key in self.transitions:
                return self.transitions[key], None
            started = perf_counter()
            transition = transition_matrix(self.data[level + "_adj"], settings.use_edge_weights)
            self.transitions[key] = transition
            return transition, perf_counter() - started

    def get(self, level, restart, settings):
        started = perf_counter()
        key = (self.graph, level, restart, settings)
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                vector, iterations, residual = self.entries[key]
                return vector, self._info("shared_hit", started, iterations, residual)
            pending = self.inflight.get(key)
            if pending is None:
                self.inflight[key] = Future()

        if pending is not None:
            try:
                vector, iterations, residual = pending.result()
            except RetrievalError as error:
                info = {**error.ppr, "cache_status": "wait",
                        "lookup_seconds": perf_counter() - started,
                        "preprocess_seconds": None, "compute_seconds": None}
                raise RetrievalError(error.code, str(error), info) from error
            return vector, self._info("wait", started, iterations, residual)

        preprocess = compute_started = None
        try:
            if type(restart) is not int or not 0 <= restart < len(self.data[level + "_adj"]):
                raise RetrievalError("PPR_INVALID_RESTART", "Invalid PPR restart node")
            (transition, dangling), preprocess = self._transition(level, settings)
            compute_started = perf_counter()
            value = personalized_pagerank(transition, dangling, restart, settings)
            compute = perf_counter() - compute_started
        except Exception as error:
            info = {
                **self._info("miss", started, None, None, preprocess=preprocess,
                             compute=None if compute_started is None else
                             perf_counter() - compute_started),
                "converged": False,
                **(getattr(error, "ppr", None) or {}),
            }
            failure = RetrievalError(getattr(error, "code", "PPR_FAILED"), str(error), info)
            with self.lock:
                self.inflight.pop(key).set_exception(failure)
            raise failure from error

        with self.lock:
            self.entries[key] = value
            if len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)
            self.inflight.pop(key).set_result(value)
        vector, iterations, residual = value
        return vector, self._info("miss", started, iterations, residual,
                                  preprocess=preprocess, compute=compute)

    @staticmethod
    def _info(status, started, iterations, residual, *, preprocess=None, compute=None):
        return {
            "cache_status": status, "lookup_seconds": perf_counter() - started,
            "preprocess_seconds": preprocess, "compute_seconds": compute,
            "iterations": iterations, "residual_l1": residual, "converged": True,
        }
