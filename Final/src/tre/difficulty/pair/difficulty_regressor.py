"""
Structural Feature Baseline Regressor for Difficulty Estimation

Trains a GradientBoostingRegressor on selected structural features
(distance, pair typology, signals, metadata flags) to predict pair difficulty.
"""

import pickle
import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from pathlib import Path
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix

from tre.difficulty.pair.feature_extraction import extract_pair_features


class DifficultyRegressor:
    """
    Predicts pair difficulty from structural features using GradientBoosting.

    Usage:
        regressor = DifficultyRegressor(selected_features=["token_distance", "is_event_event", ...])
        regressor.fit(feature_df, difficulty_series)
        predictions = regressor.predict(feature_df)
        metrics = regressor.evaluate(feature_df, difficulty_series)
        regressor.save_model("model.pkl")
    """

    def __init__(self, selected_features: Optional[List[str]] = None):
        self.selected_features = selected_features
        self.model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )
        self._is_fitted = False

    def _filter_features(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """Filter DataFrame to selected features, filling missing columns with 0."""
        if self.selected_features is None:
            return feature_df
        cols = [c for c in self.selected_features if c in feature_df.columns]
        return feature_df[cols].fillna(0.0)

    def fit(self, feature_df: pd.DataFrame, difficulty: pd.Series):
        """Train the regressor on feature matrix and difficulty scores."""
        X = self._filter_features(feature_df)
        y = difficulty.values
        self.model.fit(X, y)
        self._is_fitted = True
        print(f"Fitted on {len(X)} samples, {len(X.columns)} features")

    def predict(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Predict difficulty scores, clipped to [0, 1]."""
        X = self._filter_features(feature_df)
        preds = self.model.predict(X)
        return np.clip(preds, 0.0, 1.0)

    def evaluate(self, feature_df: pd.DataFrame, difficulty: pd.Series) -> Dict:
        """
        Evaluate regressor on test data.

        Returns dict with: mse, mae, r2, spearman_rho, spearman_p,
        feature_importances, bucket_confusion_matrix, bucket_accuracy.
        """
        preds = self.predict(feature_df)
        y = difficulty.values

        mse = mean_squared_error(y, preds)
        mae = mean_absolute_error(y, preds)
        r2 = r2_score(y, preds)
        spearman_rho, spearman_p = stats.spearmanr(y, preds)

        # Bucket accuracy: Easy [0, 0.33), Medium [0.33, 0.67), Hard [0.67, 1.0]
        def to_bucket(scores):
            return np.where(scores < 0.33, 0, np.where(scores < 0.67, 1, 2))

        y_buckets = to_bucket(y)
        pred_buckets = to_bucket(preds)
        bucket_labels = ["Easy", "Medium", "Hard"]
        cm = confusion_matrix(y_buckets, pred_buckets, labels=[0, 1, 2])
        bucket_acc = np.sum(y_buckets == pred_buckets) / len(y)

        # Feature importances
        X = self._filter_features(feature_df)
        importances = dict(zip(X.columns, self.model.feature_importances_))
        importances = dict(sorted(importances.items(), key=lambda x: -x[1]))

        return {
            "mse": mse,
            "mae": mae,
            "r2": r2,
            "spearman_rho": spearman_rho,
            "spearman_p": spearman_p,
            "feature_importances": importances,
            "bucket_confusion_matrix": cm,
            "bucket_labels": bucket_labels,
            "bucket_accuracy": bucket_acc,
            "n_samples": len(y),
        }

    def save_model(self, path: str):
        """Save regressor (model + selected features) to pickle."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model": self.model,
            "selected_features": self.selected_features,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"Saved to {path}")

    @staticmethod
    def load_model(path: str) -> "DifficultyRegressor":
        """Load a saved regressor from pickle."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        regressor = DifficultyRegressor(selected_features=data["selected_features"])
        regressor.model = data["model"]
        regressor._is_fitted = True
        return regressor

    def get_pair_difficulty(self, entity_a, entity_b, document) -> float:
        """
        Convenience: extract features for one pair and predict difficulty.

        Args:
            entity_a: First entity (Event or Timex)
            entity_b: Second entity (Event or Timex)
            document: Document object

        Returns:
            Predicted difficulty score (0.0 = easy, 1.0 = hard)
        """
        features = extract_pair_features(entity_a, entity_b, document)
        vector = features.to_feature_vector()
        df = pd.DataFrame([vector])
        return float(self.predict(df)[0])


def print_evaluation(metrics: Dict):
    """Pretty-print evaluation metrics."""
    print("=" * 60)
    print("STRUCTURAL REGRESSOR — EVALUATION")
    print("=" * 60)
    print(f"  Samples:      {metrics['n_samples']}")
    print(f"  MSE:          {metrics['mse']:.4f}")
    print(f"  MAE:          {metrics['mae']:.4f}")
    print(f"  R²:           {metrics['r2']:.4f}")
    print(f"  Spearman ρ:   {metrics['spearman_rho']:.4f}  (p={metrics['spearman_p']:.2e})")
    print(f"  Bucket acc:   {metrics['bucket_accuracy']:.4f}")

    print(f"\n  Confusion Matrix (Easy/Medium/Hard):")
    cm = metrics["bucket_confusion_matrix"]
    labels = metrics["bucket_labels"]
    header = "        " + "  ".join(f"{l:>8}" for l in labels)
    print(f"  Pred→  {header}")
    for i, label in enumerate(labels):
        row = "  ".join(f"{cm[i, j]:>8}" for j in range(len(labels)))
        print(f"  {label:<8} {row}")

    print(f"\n  Top 10 Feature Importances:")
    for i, (feat, imp) in enumerate(metrics["feature_importances"].items()):
        if i >= 10:
            break
        bar = "#" * int(imp * 200)
        print(f"    {feat:<40} {imp:.4f} {bar}")
