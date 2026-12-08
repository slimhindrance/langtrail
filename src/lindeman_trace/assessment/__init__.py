# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Datasets-driven assessment: ``assess()``, scorer types and built-in scorers."""

from lindeman_trace.assessment._runner import AssessmentResults, assess
from lindeman_trace.assessment.scorer import (
    FunctionScorer,
    Score,
    Scores,
    Scorer,
    scorer,
)
from lindeman_trace.assessment.llm_scorer import (
    CategoricalScoreConfig,
    ContinuousScoreConfig,
    LLMScorer,
    bedrock_judge,
)
from lindeman_trace.assessment.string_scorers import (
    EditDistance,
    EmbeddingDistance,
    bedrock_titan_encoder,
    edit_distance_scorer,
    embedding_distance_scorer,
    exact_match,
    exact_match_scorer,
)

__all__ = [
    "CategoricalScoreConfig",
    "ContinuousScoreConfig",
    "FunctionScorer",
    "EditDistance",
    "EmbeddingDistance",
    "Score",
    "Scores",
    "AssessmentResults",
    "LLMScorer",
    "Scorer",
    "bedrock_judge",
    "bedrock_titan_encoder",
    "edit_distance_scorer",
    "embedding_distance_scorer",
    "assess",
    "exact_match",
    "exact_match_scorer",
    "scorer",
]
