"""Compatibility imports for the former retrieval.py entry point."""

from multigrain.infra.config import boolean as boolean, integer as integer
from multigrain.infra.errors import ConfigFailure as ConfigFailure
from multigrain.retrieval.cache import PPRCache as PPRCache
from multigrain.retrieval.ppr import (
    RetrievalError as RetrievalError,
    personalized_pagerank as personalized_pagerank,
    transition_matrix as transition_matrix,
)
from multigrain.retrieval.ranking import Retrieval as Retrieval, rank_normalize as rank_normalize
from multigrain.retrieval.settings import (
    PPRSettings as PPRSettings,
    RetrievalSettings as RetrievalSettings,
)
