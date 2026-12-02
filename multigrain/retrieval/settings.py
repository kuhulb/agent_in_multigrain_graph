"""Multigrain retrieval settings."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass

from multigrain.infra.config import boolean, integer
from multigrain.infra.errors import ConfigFailure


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
