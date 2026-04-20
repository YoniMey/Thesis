from tre.difficulty.pair.feature_extraction import (
    extract_pair_features,
    extract_all_pair_features,
    get_token_distance,
    get_sentence_distance,
    get_pair_typology,
    PairFeatures,
)
from tre.difficulty.pair.difficulty_scorer import DifficultyScorer, load_difficulty_scores, PairKey
from tre.difficulty.pair.analysis import (
    build_feature_difficulty_matrix,
    compute_correlations,
    select_significant_features,
    analyze_by_relation_type,
    generate_correlation_report,
)
from tre.difficulty.pair.difficulty_regressor import DifficultyRegressor, print_evaluation
from tre.difficulty.pair.embedding_model import (
    EntityEmbedder,
    CombinedDifficultyModel,
    train_combined_model,
    load_combined_model,
    predict_pair_difficulty,
)
from tre.difficulty.pair.precompute import precompute_difficulty_scores
from tre.difficulty.pair.strategy import DifficultyStrategy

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
    "DifficultyStrategy",
]
