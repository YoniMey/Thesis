"""
Difficulty Estimation Module for Temporal Relation Extraction

This module provides tools for estimating and analyzing the difficulty of
predicting temporal relations between entity pairs. It includes:

- Feature extraction for entity pairs (distance, typology, metadata)
- Ensemble-based difficulty scoring using multiple models
- Difficulty regression for predicting pair difficulty from features
- Analysis utilities for correlation studies
"""

from tre.difficulty.pair.feature_extraction import (
    extract_pair_features,
    extract_all_pair_features,
    get_token_distance,
    get_sentence_distance,
    get_pair_typology,
    PairFeatures,
)

from tre.difficulty.pair.difficulty_scorer import (
    DifficultyScorer,
    load_difficulty_scores,
    PairKey,
)

from tre.difficulty.pair.analysis import (
    build_feature_difficulty_matrix,
    compute_correlations,
    select_significant_features,
    analyze_by_relation_type,
    generate_correlation_report,
)

from tre.difficulty.pair.difficulty_regressor import (
    DifficultyRegressor,
    print_evaluation,
)

from tre.difficulty.pair.embedding_model import (
    EntityEmbedder,
    CombinedDifficultyModel,
    train_combined_model,
    load_combined_model,
    predict_pair_difficulty,
)

from tre.difficulty.pair.precompute import (
    precompute_difficulty_scores,
)

from tre.difficulty.pair.strategy import (
    DifficultyStrategy,
)

from tre.difficulty.document.document_features import (
    DocumentFeatures,
    extract_all_document_features,
)

from tre.difficulty.document.document_difficulty import (
    DocumentDifficultyAnalyzer,
    compute_document_difficulty_scores,
    compute_document_difficulty_from_runs,
    run_feature_correlation_analysis,
    train_document_difficulty_model,
    evaluate_document_difficulty_model,
)

__all__ = [
    "extract_pair_features",
    "extract_all_pair_features",
    "get_token_distance",
    "get_sentence_distance",
    "get_pair_typology",
    "PairFeatures",
    "DifficultyScorer",
    "load_difficulty_scores",
    "PairKey",
    "build_feature_difficulty_matrix",
    "compute_correlations",
    "select_significant_features",
    "analyze_by_relation_type",
    "generate_correlation_report",
    "DifficultyRegressor",
    "print_evaluation",
    "EntityEmbedder",
    "CombinedDifficultyModel",
    "train_combined_model",
    "load_combined_model",
    "predict_pair_difficulty",
    "precompute_difficulty_scores",
    # Batch ordering strategy
    "DifficultyStrategy",
    # Document-level features
    "DocumentFeatures",
    "extract_all_document_features",
    "DocumentDifficultyAnalyzer",
    "compute_document_difficulty_scores",
    "compute_document_difficulty_from_runs",
    "run_feature_correlation_analysis",
    "train_document_difficulty_model",
    "evaluate_document_difficulty_model",
]
