"""
Document Difficulty Analysis

This module provides tools for analyzing and predicting document-level difficulty
in temporal relation extraction. It combines:

1. Feature correlation analysis (Kendall's Tau ranking)
2. Regression modeling (OLS or GradientBoosting)
3. Difficulty score computation from experiment results

Adapted from BaseLine/Features_analysis/tournament_analysis.py and regression_analysis.py
"""

import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from scipy.stats import kendalltau

from tre.difficulty.document.document_features import DocumentFeatures, extract_all_document_features
from tre.domain.document import Document


@dataclass
class FeatureCorrelation:
    """Result of correlation analysis for a single feature."""
    feature: str
    tau: float
    p_value: float
    significant: bool
    rank: int = 0


@dataclass
class DocumentDifficultyResult:
    """Difficulty analysis result for a single document."""
    doc_name: str
    actual_difficulty: float  # From Z-score
    predicted_difficulty: Optional[float] = None
    features: Dict[str, float] = field(default_factory=dict)
    f1_macro: Optional[float] = None


class DocumentDifficultyAnalyzer:
    """
    Analyzer for document-level difficulty prediction.

    Workflow:
    1. Compute difficulty scores from experiment results (Z-score based)
    2. Extract document features
    3. Run correlation analysis to identify important features
    4. Train regression model
    5. Evaluate on test documents
    """

    def __init__(self):
        self.feature_correlations: List[FeatureCorrelation] = []
        self.regression_model = None
        self.selected_features: List[str] = []
        self.training_data: List[DocumentDifficultyResult] = []

    def compute_difficulty_from_results(
        self,
        doc_results: Dict[str, Any],
        metric: str = 'f1_macro'
    ) -> Dict[str, float]:
        """
        Compute document difficulty scores from experiment results.

        Difficulty = -Z_score where Z = (doc_metric - mean) / std
        Higher difficulty = lower performance relative to other docs.

        Args:
            doc_results: Dict mapping doc_name to result object with metrics
            metric: Which metric to use for difficulty computation

        Returns:
            Dict mapping doc_name to difficulty score
        """
        # Extract metric values
        metric_values = {}
        for doc_name, result in doc_results.items():
            if hasattr(result, 'metrics') and metric in result.metrics:
                metric_values[doc_name] = result.metrics[metric]
            elif hasattr(result, metric):
                metric_values[doc_name] = getattr(result, metric)
            elif isinstance(result, dict) and metric in result:
                metric_values[doc_name] = result[metric]

        if not metric_values:
            return {}

        # Compute Z-scores
        values = list(metric_values.values())
        mean_val = np.mean(values)
        std_val = np.std(values)

        if std_val == 0:
            # All docs have same score - no difficulty differentiation
            return {name: 0.0 for name in metric_values}

        difficulty_scores = {}
        for doc_name, val in metric_values.items():
            z_score = (val - mean_val) / std_val
            # Negate: lower performance = higher difficulty
            difficulty_scores[doc_name] = -z_score

        return difficulty_scores

    def extract_features(
        self,
        docs: Dict[str, Document],
        difficulty_scores: Dict[str, float]
    ) -> List[DocumentDifficultyResult]:
        """
        Extract features from documents and combine with difficulty scores.

        Args:
            docs: Dict mapping doc_name to Document objects
            difficulty_scores: Dict mapping doc_name to difficulty score

        Returns:
            List of DocumentDifficultyResult objects
        """
        results = []
        for doc_name, doc in docs.items():
            if doc_name not in difficulty_scores:
                continue

            extractor = DocumentFeatures(doc, difficulty_score=difficulty_scores[doc_name])
            features = extractor.calculate_all()

            results.append(DocumentDifficultyResult(
                doc_name=doc_name,
                actual_difficulty=difficulty_scores[doc_name],
                features=features
            ))

        return results

    def run_correlation_analysis(
        self,
        results: List[DocumentDifficultyResult],
        significance_threshold: float = 0.05
    ) -> List[FeatureCorrelation]:
        """
        Run Kendall's Tau correlation analysis between features and difficulty.

        Args:
            results: List of DocumentDifficultyResult with features and difficulty
            significance_threshold: P-value threshold for significance

        Returns:
            List of FeatureCorrelation sorted by absolute tau (descending)
        """
        if not results:
            return []

        # Get all feature keys
        feature_keys = list(results[0].features.keys())
        Y = [r.actual_difficulty for r in results]

        correlations = []
        for feature_name in feature_keys:
            X = [r.features.get(feature_name, 0) for r in results]

            tau, p_value = kendalltau(X, Y)

            # Handle NaN results
            if np.isnan(tau):
                tau = 0.0
            if np.isnan(p_value):
                p_value = 1.0

            correlations.append(FeatureCorrelation(
                feature=feature_name,
                tau=float(tau),
                p_value=float(p_value),
                significant=p_value < significance_threshold
            ))

        # Sort by absolute tau descending and assign ranks
        correlations.sort(key=lambda x: abs(x.tau), reverse=True)
        for i, corr in enumerate(correlations):
            corr.rank = i + 1

        self.feature_correlations = correlations
        return correlations

    def train_regression_model(
        self,
        results: List[DocumentDifficultyResult],
        features_to_use: List[str] = None,
        model_type: str = 'ols'
    ) -> Dict[str, Any]:
        """
        Train a regression model to predict difficulty from features.

        Args:
            results: Training data with features and difficulty scores
            features_to_use: List of feature names to use. If None, uses top significant features.
            model_type: 'ols' for OLS regression, 'gbr' for GradientBoostingRegressor

        Returns:
            Dict with model info, coefficients, and evaluation metrics
        """
        if features_to_use is None:
            # Use significant features, or top 5 if none significant
            sig_features = [c.feature for c in self.feature_correlations if c.significant]
            features_to_use = sig_features[:5] if sig_features else [
                c.feature for c in self.feature_correlations[:5]
            ]

        self.selected_features = features_to_use
        self.training_data = results

        # Build dataframe
        data = []
        for r in results:
            row = {'difficulty': r.actual_difficulty}
            for f in features_to_use:
                row[f] = r.features.get(f, 0)
            data.append(row)

        df = pd.DataFrame(data)
        Y = df['difficulty']
        X = df[features_to_use]

        if model_type == 'ols':
            import statsmodels.api as sm
            X_const = sm.add_constant(X)
            model = sm.OLS(Y, X_const).fit()

            self.regression_model = model

            # Extract results
            coefficients = {}
            for feat in features_to_use:
                coefficients[feat] = {
                    'value': float(model.params[feat]),
                    'p_value': float(model.pvalues[feat])
                }
            coefficients['const'] = {
                'value': float(model.params['const']),
                'p_value': float(model.pvalues['const'])
            }

            return {
                'model_type': 'ols',
                'r_squared': float(model.rsquared),
                'adj_r_squared': float(model.rsquared_adj),
                'f_pvalue': float(model.f_pvalue),
                'coefficients': coefficients,
                'features_used': features_to_use,
                'n_samples': len(results)
            }

        elif model_type == 'gbr':
            from sklearn.ensemble import GradientBoostingRegressor
            from sklearn.model_selection import cross_val_score

            model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=3,
                random_state=42
            )
            model.fit(X, Y)

            self.regression_model = model

            # Cross-validation score
            cv_scores = cross_val_score(model, X, Y, cv=min(5, len(Y)), scoring='r2')

            # Feature importance
            importance = dict(zip(features_to_use, model.feature_importances_))

            return {
                'model_type': 'gbr',
                'cv_r2_mean': float(np.mean(cv_scores)),
                'cv_r2_std': float(np.std(cv_scores)),
                'feature_importance': importance,
                'features_used': features_to_use,
                'n_samples': len(results)
            }

        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def predict_difficulty(
        self,
        docs: Dict[str, Document]
    ) -> Dict[str, float]:
        """
        Predict difficulty for new documents using trained model.

        Args:
            docs: Dict mapping doc_name to Document objects

        Returns:
            Dict mapping doc_name to predicted difficulty
        """
        if self.regression_model is None:
            raise ValueError("Model not trained. Call train_regression_model first.")

        predictions = {}
        for doc_name, doc in docs.items():
            extractor = DocumentFeatures(doc)
            features = extractor.calculate_all()

            # Build feature vector
            X = np.array([[features.get(f, 0) for f in self.selected_features]])

            if hasattr(self.regression_model, 'predict'):
                # sklearn model
                pred = self.regression_model.predict(X)[0]
            else:
                # statsmodels OLS
                import statsmodels.api as sm
                X_const = sm.add_constant(X, has_constant='add')
                pred = self.regression_model.predict(X_const)[0]

            predictions[doc_name] = float(pred)

        return predictions

    def evaluate(
        self,
        docs: Dict[str, Document],
        actual_difficulty: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Evaluate model on test documents.

        Args:
            docs: Test documents
            actual_difficulty: Actual difficulty scores from experiment results

        Returns:
            Evaluation metrics including correlation, MAE, scatter data
        """
        predictions = self.predict_difficulty(docs)

        # Align predictions with actuals
        common_docs = set(predictions.keys()) & set(actual_difficulty.keys())
        if not common_docs:
            return {'error': 'No common documents between predictions and actuals'}

        pred_vals = [predictions[d] for d in common_docs]
        actual_vals = [actual_difficulty[d] for d in common_docs]

        # Compute metrics
        from scipy.stats import pearsonr, spearmanr
        pearson_r, pearson_p = pearsonr(pred_vals, actual_vals)
        spearman_r, spearman_p = spearmanr(pred_vals, actual_vals)
        mae = np.mean(np.abs(np.array(pred_vals) - np.array(actual_vals)))
        rmse = np.sqrt(np.mean((np.array(pred_vals) - np.array(actual_vals))**2))

        # Scatter data for visualization
        scatter_data = [
            {'doc': d, 'predicted': predictions[d], 'actual': actual_difficulty[d]}
            for d in common_docs
        ]

        return {
            'n_docs': len(common_docs),
            'pearson_r': float(pearson_r),
            'pearson_p': float(pearson_p),
            'spearman_r': float(spearman_r),
            'spearman_p': float(spearman_p),
            'mae': float(mae),
            'rmse': float(rmse),
            'scatter_data': scatter_data
        }

    def save(self, output_path: str):
        """Save analyzer state including model and feature correlations."""
        state = {
            'feature_correlations': [
                {'feature': c.feature, 'tau': c.tau, 'p_value': c.p_value,
                 'significant': c.significant, 'rank': c.rank}
                for c in self.feature_correlations
            ],
            'selected_features': self.selected_features,
        }

        # Save state
        with open(output_path, 'wb') as f:
            pickle.dump({
                'state': state,
                'model': self.regression_model
            }, f)

    def load(self, input_path: str):
        """Load analyzer state from file."""
        with open(input_path, 'rb') as f:
            data = pickle.load(f)

        state = data['state']
        self.regression_model = data['model']
        self.selected_features = state['selected_features']
        self.feature_correlations = [
            FeatureCorrelation(**c) for c in state['feature_correlations']
        ]


# Convenience functions

def compute_document_difficulty_scores(
    doc_results: Dict[str, Any],
    metric: str = 'f1_macro'
) -> Dict[str, float]:
    """Compute difficulty scores from experiment results (single run)."""
    analyzer = DocumentDifficultyAnalyzer()
    return analyzer.compute_difficulty_from_results(doc_results, metric)


def compute_document_difficulty_from_runs(
    pairs_results: List[Any],
    closure_results: List[Any],
    metric: str = 'f1_macro'
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Compute document difficulty scores from multiple experiment runs.

    For each run, computes per-document Z-scores (normalized within that run).
    Then averages Z-scores within each group (pairs, closure) and combines
    with equal weight: difficulty = -(0.5 * mean_Z_pairs + 0.5 * mean_Z_closure).

    Args:
        pairs_results: List of ExperimentResults from pairs-classification runs.
        closure_results: List of ExperimentResults from closure runs.
        metric: Per-document metric to use (default: 'f1_macro').

    Returns:
        Tuple of:
        - Dict mapping doc_name to difficulty score
        - Dict with detailed info (per-run Z-scores, group averages, run counts)
    """
    if not pairs_results and not closure_results:
        return {}, {'error': 'No results provided'}

    analyzer = DocumentDifficultyAnalyzer()

    # Collect per-run Z-scores for each group
    pairs_z_per_run = []  # List of Dict[doc_name, z_score]
    closure_z_per_run = []

    for result in pairs_results:
        z_scores = analyzer.compute_difficulty_from_results(result.doc_results, metric)
        # compute_difficulty_from_results returns -Z_score (i.e. difficulty),
        # but we want raw Z-scores for averaging, so negate back
        raw_z = {doc: -val for doc, val in z_scores.items()}
        pairs_z_per_run.append(raw_z)

    for result in closure_results:
        z_scores = analyzer.compute_difficulty_from_results(result.doc_results, metric)
        raw_z = {doc: -val for doc, val in z_scores.items()}
        closure_z_per_run.append(raw_z)

    # Gather all doc names across all runs
    all_docs = set()
    for z_dict in pairs_z_per_run + closure_z_per_run:
        all_docs.update(z_dict.keys())

    # Compute group-level average Z-score per doc
    def _group_average(z_per_run: List[Dict[str, float]]) -> Dict[str, float]:
        if not z_per_run:
            return {}
        avg = {}
        for doc in all_docs:
            values = [run_z[doc] for run_z in z_per_run if doc in run_z]
            if values:
                avg[doc] = float(np.mean(values))
        return avg

    pairs_avg_z = _group_average(pairs_z_per_run)
    closure_avg_z = _group_average(closure_z_per_run)

    # Weighted combination: 0.5 * pairs + 0.5 * closure
    # For docs only in one group, use that group's score with full weight
    difficulty_scores = {}
    for doc in all_docs:
        has_pairs = doc in pairs_avg_z
        has_closure = doc in closure_avg_z

        if has_pairs and has_closure:
            combined_z = 0.5 * pairs_avg_z[doc] + 0.5 * closure_avg_z[doc]
        elif has_pairs:
            combined_z = pairs_avg_z[doc]
        else:
            combined_z = closure_avg_z[doc]

        # Negate: lower performance (negative Z) → higher difficulty (positive)
        difficulty_scores[doc] = -combined_z

    # Build detailed info for transparency
    details = {
        'n_pairs_runs': len(pairs_results),
        'n_closure_runs': len(closure_results),
        'pairs_z_per_run': pairs_z_per_run,
        'closure_z_per_run': closure_z_per_run,
        'pairs_avg_z': pairs_avg_z,
        'closure_avg_z': closure_avg_z,
        'per_doc': {
            doc: {
                'difficulty': difficulty_scores[doc],
                'pairs_z': pairs_avg_z.get(doc),
                'closure_z': closure_avg_z.get(doc),
            }
            for doc in all_docs
        }
    }

    return difficulty_scores, details


def run_feature_correlation_analysis(
    docs: Dict[str, Document],
    difficulty_scores: Dict[str, float],
    output_path: str = None
) -> List[FeatureCorrelation]:
    """
    Run correlation analysis and optionally save results.

    Returns ranked list of feature correlations.
    """
    analyzer = DocumentDifficultyAnalyzer()
    results = analyzer.extract_features(docs, difficulty_scores)
    correlations = analyzer.run_correlation_analysis(results)

    if output_path:
        output_data = {
            'standings': [
                {'rank': c.rank, 'feature': c.feature, 'tau': c.tau,
                 'p_value': c.p_value, 'significant': c.significant}
                for c in correlations
            ],
            'raw_data': [
                {'doc_name': r.doc_name, 'difficulty': r.actual_difficulty,
                 'features': r.features}
                for r in results
            ]
        }
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)

    return correlations


def train_document_difficulty_model(
    docs: Dict[str, Document],
    difficulty_scores: Dict[str, float],
    features_to_use: List[str] = None,
    model_type: str = 'ols',
    output_path: str = None
) -> Tuple[DocumentDifficultyAnalyzer, Dict[str, Any]]:
    """
    Train a document difficulty prediction model.

    Args:
        docs: Training documents
        difficulty_scores: Difficulty scores for training docs
        features_to_use: Features to use (None = auto-select)
        model_type: 'ols' or 'gbr'
        output_path: Path to save trained model

    Returns:
        Tuple of (analyzer, model_info)
    """
    analyzer = DocumentDifficultyAnalyzer()
    results = analyzer.extract_features(docs, difficulty_scores)
    analyzer.run_correlation_analysis(results)
    model_info = analyzer.train_regression_model(results, features_to_use, model_type)

    if output_path:
        analyzer.save(output_path)

    return analyzer, model_info


def evaluate_document_difficulty_model(
    analyzer: DocumentDifficultyAnalyzer,
    test_docs: Dict[str, Document],
    actual_difficulty: Dict[str, float]
) -> Dict[str, Any]:
    """Evaluate a trained model on test documents."""
    return analyzer.evaluate(test_docs, actual_difficulty)
