"""Multigrain retrieval ppr."""

from __future__ import annotations

from scipy.sparse import csr_matrix
import numpy as np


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
