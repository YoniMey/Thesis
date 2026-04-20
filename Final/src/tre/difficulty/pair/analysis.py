"""
Correlation Analysis & Feature Selection for Difficulty Estimation

Bridges feature extraction and difficulty scores to:
- Build aligned feature/difficulty matrices
- Compute Pearson/Spearman correlations with significance testing
- Select statistically significant features via mutual information
- Generate summary reports
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression

from tre.domain.document import Document
from tre.domain.entities import EventInstance
from tre.difficulty.pair.feature_extraction import extract_pair_features
from tre.difficulty.pair.difficulty_scorer import PairKey


def build_feature_difficulty_matrix(
    docs: List[Document],
    difficulty_scores: Dict[PairKey, float],
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build aligned feature matrix and difficulty vector from documents and scores.

    Iterates each document's TLinks, extracts features per pair, and matches
    to pre-computed difficulty scores by PairKey.

    Args:
        docs: Documents whose TLinks to process.
        difficulty_scores: Pre-computed difficulty scores keyed by
            (doc_name, source.format_str(), target.format_str()).

    Returns:
        (feature_df, difficulty_series) — aligned by index.
        feature_df columns are the numeric feature names from to_feature_vector().
    """
    rows = []
    scores = []

    for doc in docs:
        for tlink in doc.tlink_closure.get_tlinks(relation_mode="all"):
            src = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
            tgt = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
            key = (doc.name, src.format_str(), tgt.format_str())

            score = difficulty_scores.get(key)
            if score is None:
                continue

            features = extract_pair_features(src, tgt, doc)
            vector = features.to_feature_vector()
            rows.append(vector)
            scores.append(score)

    feature_df = pd.DataFrame(rows)
    difficulty_series = pd.Series(scores, name="difficulty")

    print(f"Built matrix: {len(feature_df)} pairs x {len(feature_df.columns)} features")
    print(f"  Difficulty — mean: {difficulty_series.mean():.3f}, "
          f"median: {difficulty_series.median():.3f}")

    return feature_df, difficulty_series


def compute_correlations(
    feature_df: pd.DataFrame,
    difficulty: pd.Series,
) -> pd.DataFrame:
    """
    Compute Pearson and Spearman correlation between each feature and difficulty.

    Drops constant (zero-variance) features before computing.

    Args:
        feature_df: Numeric feature matrix.
        difficulty: Difficulty scores aligned with feature_df.

    Returns:
        DataFrame with columns: feature, pearson_r, pearson_p, spearman_rho,
        spearman_p, abs_pearson, abs_spearman — sorted by abs_spearman descending.
    """
    # Drop constant features
    variances = feature_df.var()
    non_constant = variances[variances > 0].index.tolist()
    dropped = len(feature_df.columns) - len(non_constant)
    if dropped > 0:
        print(f"Dropped {dropped} constant features (zero variance)")

    results = []
    for col in non_constant:
        x = feature_df[col].values
        y = difficulty.values

        # Skip if all values are NaN
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 3:
            continue

        x_clean, y_clean = x[mask], y[mask]

        pr, pp = stats.pearsonr(x_clean, y_clean)
        sr, sp = stats.spearmanr(x_clean, y_clean)

        results.append({
            "feature": col,
            "pearson_r": pr,
            "pearson_p": pp,
            "spearman_rho": sr,
            "spearman_p": sp,
            "abs_pearson": abs(pr),
            "abs_spearman": abs(sr),
        })

    corr_df = pd.DataFrame(results).sort_values("abs_spearman", ascending=False)
    corr_df = corr_df.reset_index(drop=True)

    print(f"Computed correlations for {len(corr_df)} features")
    return corr_df


def select_significant_features(
    feature_df: pd.DataFrame,
    difficulty: pd.Series,
    p_threshold: float = 0.05,
    correction: str = "bonferroni",
    mi_threshold: float = 0.0,
    random_state: int = 42,
) -> Tuple[List[str], pd.DataFrame]:
    """
    Select features that are statistically significant and informative.

    Two-stage filtering:
    1. Keep features where Spearman p-value < corrected threshold.
    2. Among those, compute mutual information and optionally prune low-MI features.

    Args:
        feature_df: Numeric feature matrix.
        difficulty: Difficulty scores.
        p_threshold: Raw significance level (before correction).
        correction: Multiple-testing correction — "bonferroni" or "none".
        mi_threshold: Minimum mutual information to keep a feature (0.0 = keep all significant).
        random_state: Random state for MI estimation.

    Returns:
        (selected_feature_names, selection_report_df) where the report includes
        correlation stats and MI scores for all significant features.
    """
    corr_df = compute_correlations(feature_df, difficulty)

    # Apply multiple-testing correction
    n_tests = len(corr_df)
    if correction == "bonferroni":
        effective_threshold = p_threshold / n_tests
        print(f"Bonferroni correction: {p_threshold} / {n_tests} = {effective_threshold:.6f}")
    else:
        effective_threshold = p_threshold

    # Stage 1: significance filter
    significant = corr_df[corr_df["spearman_p"] < effective_threshold].copy()
    print(f"Stage 1 — significant features (p < {effective_threshold:.6f}): "
          f"{len(significant)} / {n_tests}")

    if len(significant) == 0:
        print("No features passed significance test. "
              "Consider using correction='none' or increasing p_threshold.")
        return [], corr_df

    # Stage 2: mutual information
    sig_features = significant["feature"].tolist()
    X_sig = feature_df[sig_features].values

    # Replace NaN with 0 for MI computation
    X_sig = np.nan_to_num(X_sig, nan=0.0)

    mi_scores = mutual_info_regression(
        X_sig, difficulty.values, random_state=random_state, n_neighbors=5
    )
    significant = significant.copy()
    significant["mutual_info"] = mi_scores

    # Filter by MI threshold
    if mi_threshold > 0:
        before = len(significant)
        significant = significant[significant["mutual_info"] >= mi_threshold]
        print(f"Stage 2 — MI >= {mi_threshold}: {len(significant)} / {before}")

    # Sort by MI descending for final ranking
    significant = significant.sort_values("mutual_info", ascending=False).reset_index(drop=True)

    selected = significant["feature"].tolist()
    print(f"Selected {len(selected)} features")

    return selected, significant


def analyze_by_relation_type(
    docs: List[Document],
    difficulty_scores: Dict[PairKey, float],
    start_point: bool = True,
) -> pd.DataFrame:
    """
    Stratify difficulty scores by gold relation type.

    Checks whether difficulty is simply a proxy for relation type.

    Args:
        docs: Documents to analyze.
        difficulty_scores: Pre-computed difficulty scores.
        start_point: Whether to use start-point relation mode.

    Returns:
        DataFrame with columns: relation, count, mean_difficulty, median_difficulty, std.
    """
    from tre.domain.temporal_relations import Relations, get_separate_relations

    rows = []
    for doc in docs:
        for tlink in doc.tlink_closure.get_tlinks(relation_mode="all"):
            src = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
            tgt = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
            key = (doc.name, src.format_str(), tgt.format_str())

            score = difficulty_scores.get(key)
            if score is None:
                continue

            rel = tlink.relation
            if not rel.is_single_relation():
                rel = Relations.UNKNOWN_START_POINT if start_point else Relations.UNKNOWN
            rows.append({"relation": rel.name, "difficulty": score})

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()

    summary = df.groupby("relation")["difficulty"].agg(
        count="count", mean_difficulty="mean", median_difficulty="median", std="std"
    ).sort_values("mean_difficulty", ascending=False).reset_index()

    return summary


def generate_correlation_report(
    corr_df: pd.DataFrame,
    selected_features: List[str],
    selection_df: pd.DataFrame = None,
    relation_summary: pd.DataFrame = None,
    top_n: int = 25,
    save_path: str = None,
) -> str:
    """
    Generate a formatted correlation analysis report.

    Args:
        corr_df: Full correlation results from compute_correlations().
        selected_features: Final selected feature names.
        selection_df: Selection report with MI scores (from select_significant_features).
        relation_summary: Relation-type stratification (from analyze_by_relation_type).
        top_n: Number of top features to show.
        save_path: Optional file path to save the report.

    Returns:
        Formatted report string.
    """
    lines = []
    lines.append("=" * 70)
    lines.append("CORRELATION ANALYSIS & FEATURE SELECTION REPORT")
    lines.append("=" * 70)

    # Overview
    lines.append(f"\nTotal features analyzed: {len(corr_df)}")
    lines.append(f"Features selected: {len(selected_features)}")

    # Top correlated features
    lines.append(f"\n--- Top {top_n} Features by Spearman |rho| ---")
    lines.append(f"{'Feature':<40} {'Spearman':>10} {'p-value':>12} {'Pearson':>10} {'p-value':>12}")
    lines.append("-" * 86)
    for _, row in corr_df.head(top_n).iterrows():
        lines.append(
            f"{row['feature']:<40} {row['spearman_rho']:>10.4f} {row['spearman_p']:>12.2e} "
            f"{row['pearson_r']:>10.4f} {row['pearson_p']:>12.2e}"
        )

    # Selected features with MI
    if selection_df is not None and len(selection_df) > 0:
        lines.append(f"\n--- Selected Features (ranked by Mutual Information) ---")
        lines.append(f"{'Feature':<40} {'MI':>10} {'Spearman':>10} {'p-value':>12}")
        lines.append("-" * 74)
        for _, row in selection_df.iterrows():
            lines.append(
                f"{row['feature']:<40} {row['mutual_info']:>10.5f} "
                f"{row['spearman_rho']:>10.4f} {row['spearman_p']:>12.2e}"
            )

    # Relation type stratification
    if relation_summary is not None and len(relation_summary) > 0:
        lines.append(f"\n--- Difficulty by Relation Type ---")
        lines.append(f"{'Relation':<25} {'Count':>8} {'Mean':>10} {'Median':>10} {'Std':>10}")
        lines.append("-" * 65)
        for _, row in relation_summary.iterrows():
            std_str = f"{row['std']:.4f}" if pd.notna(row['std']) else "N/A"
            lines.append(
                f"{row['relation']:<25} {row['count']:>8.0f} {row['mean_difficulty']:>10.4f} "
                f"{row['median_difficulty']:>10.4f} {std_str:>10}"
            )

    lines.append("\n" + "=" * 70)

    report = "\n".join(lines)

    if save_path:
        with open(save_path, "w") as f:
            f.write(report)
        print(f"Report saved to {save_path}")

    return report
