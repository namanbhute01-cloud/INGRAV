"""Temporal aggregation for Module 02."""

from __future__ import annotations

from .aggregator import AnprAggregator, ConsensusPolicy
from .consensus import (
    ConsensusResult,
    aggregate,
    hamming_distance,
    observation_weight,
)

__all__ = [
    "AnprAggregator",
    "ConsensusPolicy",
    "ConsensusResult",
    "aggregate",
    "hamming_distance",
    "observation_weight",
]
