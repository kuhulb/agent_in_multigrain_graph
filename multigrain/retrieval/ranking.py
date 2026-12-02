"""Multigrain retrieval ranking."""

from __future__ import annotations

from scipy.stats import rankdata
from time import perf_counter
import numpy as np

from multigrain.retrieval.cache import PPRCache
from multigrain.retrieval.ppr import RetrievalError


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
        if cache is None and settings.mode == "semantic_ppr":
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
        if not all(np.isfinite(s) for s in semantic.values()):
            raise RetrievalError("INVALID_EMBEDDING", "Nonfinite semantic similarity")
        semantic_seconds = perf_counter() - started
        trace["semantic_seconds"] = semantic_seconds
        trace["ranking_seconds"] = semantic_seconds
        if candidates and self.settings.mode == "semantic_ppr":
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
            trace["normalization_sort_seconds"] = perf_counter() - started_sort
            trace["ranking_seconds"] = semantic_seconds + trace["normalization_sort_seconds"]
        else:
            ranked = sorted(candidates, key=lambda n: (-semantic[n], n))
            scores = {node: {"semantic_raw": score} for node, score in semantic.items()}
            trace["ranking_seconds"] = perf_counter() - started
            trace["normalization_sort_seconds"] = trace["ranking_seconds"] - semantic_seconds
        self.rankings[key] = ranked, scores
        return ranked, scores
