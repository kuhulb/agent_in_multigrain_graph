"""Stage 2 candidate ranking and lazy personalized PageRank."""

from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import asdict, dataclass
from threading import Lock
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

from experiment_io import ConfigFailure, boolean, integer


@dataclass(frozen=True)
class PPRSettings:
    restart_probability: float = 0.15
    use_edge_weights: bool = False
    tolerance: float = 1e-8
    max_iterations: int = 300


@dataclass(frozen=True)
class RetrievalSettings:
    mode: str = "target_ppr"
    semantic_weight: float = 0.7
    normalization: str = "rank"
    expose_structural_scores_to_agent: bool = False
    debug_candidates: bool = False
    ppr: PPRSettings = PPRSettings()

    @classmethod
    def from_config(cls, config):
        env = {**cls().env(), **config}
        mode = env["AGENT_RETRIEVAL_MODE"]
        if mode not in ("legacy", "target_semantic", "target_ppr"):
            raise ConfigFailure("Invalid AGENT_RETRIEVAL_MODE")
        if env["AGENT_RETRIEVAL_NORMALIZATION"] != "rank":
            raise ConfigFailure("AGENT_RETRIEVAL_NORMALIZATION must be rank")
        try:
            weight = float(env["AGENT_RETRIEVAL_SEMANTIC_WEIGHT"])
            expose = boolean(env, "AGENT_RETRIEVAL_EXPOSE_STRUCTURAL_SCORES_TO_AGENT")
            debug = boolean(env, "AGENT_RETRIEVAL_DEBUG_CANDIDATES")
            ppr = PPRSettings(
                restart_probability=float(env["AGENT_RETRIEVAL_PPR_RESTART_PROBABILITY"]),
                use_edge_weights=boolean(env, "AGENT_RETRIEVAL_PPR_USE_EDGE_WEIGHTS"),
                tolerance=float(env["AGENT_RETRIEVAL_PPR_TOLERANCE"]),
                max_iterations=integer(env, "AGENT_RETRIEVAL_PPR_MAX_ITERATIONS", minimum=1),
            )
        except (ValueError, TypeError, OverflowError) as error:
            raise ConfigFailure(f"Invalid retrieval configuration: {error}") from error
        if not 0 <= weight <= 1:
            raise ConfigFailure("AGENT_RETRIEVAL_SEMANTIC_WEIGHT must be in [0, 1]")
        if not 0 < ppr.restart_probability <= 1:
            raise ConfigFailure("AGENT_RETRIEVAL_PPR_RESTART_PROBABILITY must be in (0, 1]")
        if not 0 < ppr.tolerance < 1:
            raise ConfigFailure("AGENT_RETRIEVAL_PPR_TOLERANCE must be in (0, 1)")
        if expose and mode != "target_ppr":
            raise ConfigFailure("Exposing structural scores requires target_ppr")
        return cls(mode, weight, expose_structural_scores_to_agent=expose,
                   debug_candidates=debug, ppr=ppr)

    def env(self):
        fields = asdict(self)
        fields.update({f"ppr_{key}": value for key, value in fields.pop("ppr").items()})
        return {
            f"AGENT_RETRIEVAL_{name.upper()}": str(value).lower()
            for name, value in fields.items()
        }


class RetrievalError(ValueError):
    def __init__(self, code, message, ppr=None):
        super().__init__(message)
        self.code = code
        self.ppr = ppr


def transition_matrix(adjacency, weighted):
    nodes, targets, weights = [], [], []
    for node, neighbors in enumerate(adjacency):
        edges = neighbors.items() if weighted and isinstance(neighbors, dict) else (
            (target, 1.0) for target in neighbors
        )
        for target, weight in edges:
            nodes.append(node)
            targets.append(target)
            weights.append(weight)
    shape = (len(adjacency), len(adjacency))
    matrix = csr_matrix((weights, (nodes, targets)), shape=shape, dtype=np.float64)
    if not np.isfinite(matrix.data).all() or np.any(matrix.data <= 0):
        raise ValueError("Invalid PPR edge weights")
    mass = np.asarray(matrix.sum(axis=1)).ravel()
    if not np.isfinite(mass).all():
        raise ValueError("Invalid PPR transition mass")
    matrix.data /= np.repeat(mass, np.diff(matrix.indptr))
    return matrix.T.tocsr(), mass == 0


def personalized_pagerank(transition, dangling, restart, settings):
    probability = np.zeros(transition.shape[0], dtype=np.float64)
    probability[restart] = 1.0
    rho = settings.restart_probability
    residual = None
    for iteration in range(1, settings.max_iterations + 1):
        next_probability = (1 - rho) * (transition @ probability)
        next_probability[restart] += rho + (1 - rho) * probability[dangling].sum()
        residual = float(np.abs(next_probability - probability).sum())
        if residual <= settings.tolerance:
            if (
                not np.isfinite(next_probability).all()
                or np.any(next_probability < 0)
                or not np.isclose(next_probability.sum(), 1.0, rtol=0, atol=1e-10)
            ):
                raise RetrievalError("PPR_INVALID_VECTOR", "Invalid PPR probability vector")
            next_probability.setflags(write=False)
            return next_probability, iteration, residual
        probability = next_probability
    raise RetrievalError(
        "PPR_NON_CONVERGENCE", "Personalized PageRank did not converge",
        {"converged": False, "iterations": settings.max_iterations, "residual_l1": residual},
    )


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


def rank_normalize(scores):
    if len(scores) < 2:
        return np.full(len(scores), 0.5, dtype=np.float64)
    ranks = rankdata(-np.asarray(scores, dtype=np.float64), method="average")
    return (len(scores) - ranks) / (len(scores) - 1)


class Retrieval:
    """Keep PPR vectors for a sample and reuse rankings during context packing."""

    def __init__(self, data, settings, cache=None):
        self.data = data
        self.settings = settings
        self.cache = cache
        if cache is None and settings.mode == "target_ppr":
            self.cache = PPRCache(data)
        self.vectors = {}
        self.rankings = {}

    def rank(self, target, level, source, candidates, similarity, trace):
        key = (target, level, source, tuple(candidates))
        if key in self.rankings:
            return self.rankings[key]
        started = perf_counter()
        try:
            semantic = {node: similarity(node) for node in candidates}
        except (KeyError, IndexError, ValueError, TypeError) as error:
            raise RetrievalError("INVALID_EMBEDDING", "Missing or incompatible retrieval vector") from error
        if self.settings.mode != "legacy" and not all(np.isfinite(s) for s in semantic.values()):
            raise RetrievalError("INVALID_EMBEDDING", "Nonfinite semantic similarity")
        semantic_seconds = perf_counter() - started
        trace["ranking_seconds"] = semantic_seconds
        if candidates and self.settings.mode == "target_ppr":
            restart = target
            if level == "coarse":
                try:
                    restart = self.data["mapping"][target]
                except (KeyError, IndexError, TypeError) as error:
                    raise RetrievalError("PPR_INVALID_RESTART", "Missing coarse restart mapping") from error
            if type(restart) is not int:
                raise RetrievalError("PPR_INVALID_RESTART", "Invalid PPR restart node")
            trace["ppr_restart_id"] = restart
            vector_key = (level, restart)
            if vector_key in self.vectors:
                vector, iterations, residual = self.vectors[vector_key]
                trace["ppr"] = PPRCache._info("task_hit", perf_counter(), iterations, residual)
            else:
                vector, trace["ppr"] = self.cache.get(level, restart, self.settings.ppr)
                self.vectors[vector_key] = vector, trace["ppr"]["iterations"], trace["ppr"]["residual_l1"]
            started_sort = perf_counter()
            structure = [float(vector[node]) for node in candidates]
            sem_rank = rank_normalize(list(semantic.values()))
            str_rank = rank_normalize(structure)
            weight = self.settings.semantic_weight
            fused = weight * sem_rank + (1 - weight) * str_rank
            scores = {
                node: {
                    "semantic_raw": semantic[node], "structural_raw": raw,
                    "semantic_normalized": float(sem), "structural_normalized": float(struct),
                    "fusion_score": float(score),
                }
                for node, raw, sem, struct, score in zip(candidates, structure, sem_rank, str_rank, fused)
            }
            ranked = sorted(candidates, key=lambda n: (
                -scores[n]["fusion_score"], -semantic[n], -scores[n]["structural_raw"], n,
            ))
            trace["ranking_seconds"] = semantic_seconds + (perf_counter() - started_sort)
        else:
            ranked = sorted(candidates, key=lambda n: (-semantic[n], n))
            scores = {node: {"semantic_raw": score} for node, score in semantic.items()}
            trace["ranking_seconds"] = perf_counter() - started
        self.rankings[key] = ranked, scores
        return ranked, scores
