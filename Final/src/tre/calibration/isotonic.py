"""
Supervised Post-Hoc Calibration (Isotonic Regression) for DSPy confidence scores.

This script is designed to work with the existing baseline pipeline:
- Predictions are stored as `entities.TLink` objects, optionally with `confidence_score` (0-100).
- Experiments persist `Results.ExperimentResults` and `Results.DocumentResult` objects (pickle).

We calibrate confidence scores into better probabilities of correctness:
    raw_score (confidence) -> P(prediction is correct)

Main features:
- Fit `sklearn.isotonic.IsotonicRegression` with out_of_bounds="clip", y_min=0, y_max=1
- Expected Calibration Error (ECE) before/after calibration
- A small web dashboard (HTML + Plotly JS) saved as an HTML file to visualize reliability diagram + histogram
- `predict_calibrated(raw_score)` wrapper that loads the trained calibrator and returns a corrected probability
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.isotonic import IsotonicRegression

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from tre.extraction.results import DocumentResult, ExperimentResults
from tre.domain.entities import TLink, EventInstance
from tre.domain.temporal_relations import Relations, get_separate_relations


@dataclass
class CalibrationDataset:
    """A simple container for calibration points."""

    raw_scores: np.ndarray  # shape (N,), float in [0,1]
    labels: np.ndarray  # shape (N,), int in {0,1}
    meta: List[Dict]  # optional per-point metadata for debugging/inspection


def _to_probability(raw_score: Union[int, float, None]) -> Optional[float]:
    """
    Convert a raw confidence score into a probability in [0,1].

    Supports:
    - None -> None
    - 0..1 -> treated as already a probability
    - 0..100 -> divided by 100
    """
    if raw_score is None:
        return None
    try:
        x = float(raw_score)
    except (TypeError, ValueError):
        return None

    if x > 1.0:
        x = x / 100.0
    # robust clipping
    return float(min(1.0, max(0.0, x)))


def _predicted_top1_relation(tlink: TLink) -> Relations:
    """
    Get the top-1 predicted relation for a TLink.

    The codebase sometimes represents relations as sets/bitmasks via `Relations`.
    We reuse `get_separate_relations(..., exclude_unknown=False)` and take the first relation.
    """
    relations = get_separate_relations(tlink.relation, exclude_unknown=False)
    if not relations:
        return Relations.UNKNOWN
    return relations[0]


def _build_gold_relation_map(gold_tlinks: Sequence[TLink]) -> Dict[Tuple[object, object], Relations]:
    """
    Map (source, target) -> gold relation enum, normalizing EventInstance to Event.
    """
    gold_map: Dict[Tuple[object, object], Relations] = {}
    for tl in gold_tlinks:
        source = tl.source.event if isinstance(tl.source, EventInstance) else tl.source
        target = tl.target.event if isinstance(tl.target, EventInstance) else tl.target
        gold_rel = tl.relation if tl.relation.is_single_relation() else Relations.UNKNOWN
        gold_map[(source, target)] = gold_rel
    return gold_map


def extract_calibration_dataset(
    doc_results: Sequence[DocumentResult],
    subset: Literal["direct_predictions", "predicted_tlinks", "all_with_confidence"] = "predicted_tlinks",
    ignore_gold_unknown: bool = True,
) -> CalibrationDataset:
    """
    Extract (raw_score, label) pairs from a list of DocumentResult objects.

    Args:
        doc_results: list of `Results.DocumentResult` (as produced by `experiments_utils.run_tlinks_extraction`)
        subset:
            - "direct_predictions": use only LLM-direct predictions (best source of confidence_score)
            - "predicted_tlinks": use the final predicted set (confidence may be missing for inferred links)
            - "all_with_confidence": union of all predicted links that contain a confidence_score
        ignore_gold_unknown: if True, skip pairs whose gold relation is UNKNOWN (often ambiguous / not supervised)

    Returns:
        CalibrationDataset with raw_scores in [0,1] and labels in {0,1}.
    """
    raw_scores: List[float] = []
    labels: List[int] = []
    meta: List[Dict] = []

    for doc_res in doc_results:
        gold_map = _build_gold_relation_map(doc_res.gold_tlinks)

        if subset == "direct_predictions":
            candidates = list(doc_res.direct_predictions or [])
        elif subset == "predicted_tlinks":
            candidates = list(doc_res.predicted_tlinks or [])
        elif subset == "all_with_confidence":
            candidates = []
            # prefer the direct ones (they typically hold explanation/confidence)
            candidates.extend(list(doc_res.direct_predictions or []))
            candidates.extend(list(doc_res.predicted_tlinks or []))
            candidates.extend(list(doc_res.inferred_tlinks or []))
            candidates.extend(list(doc_res.corrected_tlinks or []))
        else:
            raise ValueError(f"Invalid subset: {subset}")

        for tl in candidates:
            # normalize pair
            source = tl.source.event if isinstance(tl.source, EventInstance) else tl.source
            target = tl.target.event if isinstance(tl.target, EventInstance) else tl.target
            if (source, target) not in gold_map:
                print(f"({source}, {target}) not in gold_map")
                continue

            gold_rel = gold_map[(source, target)]
            if ignore_gold_unknown and gold_rel == Relations.UNKNOWN:
                continue

            raw_conf = getattr(tl, "confidence_score", None)
            if raw_conf is None:
                raw_conf = getattr(tl, "calibrated_confidence_score", None)
            prob = _to_probability(raw_conf)
            if prob is None:
                continue

            pred_rel = _predicted_top1_relation(tl)
            is_correct = int(pred_rel == gold_rel)

            raw_scores.append(prob)
            labels.append(is_correct)
            meta.append(
                {
                    "doc": doc_res.doc_name,
                    "pair": (getattr(source, "format_str", lambda: str(source))(), getattr(target, "format_str", lambda: str(target))()),
                    "gold": gold_rel.name,
                    "pred": pred_rel.name,
                    "raw_score": prob,
                }
            )

    return CalibrationDataset(
        raw_scores=np.asarray(raw_scores, dtype=float),
        labels=np.asarray(labels, dtype=int),
        meta=meta,
    )


def expected_calibration_error(
    confidences: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Compute Expected Calibration Error (ECE).

    ECE is the weighted average over bins of:
        | accuracy(bin) - confidence(bin) |

    Args:
        confidences: predicted probabilities, shape (N,), in [0,1]
        labels: binary correctness labels, shape (N,), in {0,1}
        n_bins: number of bins M
    """
    if confidences.size == 0:
        return 0.0
    if confidences.shape != labels.shape:
        raise ValueError(f"Shape mismatch: confidences {confidences.shape} vs labels {labels.shape}")

    conf = np.clip(confidences.astype(float), 0.0, 1.0)
    y = labels.astype(int)

    # bins are [0,0.1),...,[0.9,1.0] with the last including 1.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = conf.size

    for i in range(n_bins):
        left, right = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= left) & (conf <= right)
        else:
            mask = (conf >= left) & (conf < right)

        if not np.any(mask):
            continue

        bin_conf = float(np.mean(conf[mask]))
        bin_acc = float(np.mean(y[mask]))
        weight = float(np.sum(mask)) / float(n)
        ece += weight * abs(bin_acc - bin_conf)

    return float(ece)


def fit_isotonic_regressor(raw_scores: np.ndarray, labels: np.ndarray) -> IsotonicRegression:
    """
    Fit an Isotonic Regression calibrator mapping raw_score -> P(correct).

    Crucial parameters (as required):
    - out_of_bounds="clip"
    - y_min=0, y_max=1
    """
    x = np.clip(raw_scores.astype(float), 0.0, 1.0)
    y = np.clip(labels.astype(float), 0.0, 1.0)

    reg = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    reg.fit(x, y)
    return reg


def save_calibrator(regressor: IsotonicRegression, path: str) -> None:
    """Persist the calibrator to disk (pickle)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(regressor, f)


def load_calibrator(path: str) -> IsotonicRegression:
    """Load a persisted isotonic calibrator."""
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, IsotonicRegression):
        raise TypeError(f"Expected IsotonicRegression, got {type(obj)} from {path}")
    return obj


def predict_calibrated(raw_score: Union[int, float], model_path: str = "BaseLine/isotonic_calibrator.pkl") -> float:
    """
    Inference wrapper: load the trained regressor and return calibrated probability.

    Args:
        raw_score: confidence score (0..100 or 0..1)
        model_path: path to a pickled IsotonicRegression model
    """
    reg = load_calibrator(model_path)
    p = _to_probability(raw_score)
    if p is None:
        return 0.0
    return float(reg.predict([p])[0])


def _reliability_bins(
    confidences: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> Dict[str, List[float]]:
    """Compute bin centers + avg confidence + accuracy per bin for plotting."""
    conf = np.clip(confidences.astype(float), 0.0, 1.0)
    y = labels.astype(int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    xs: List[float] = []
    avg_conf: List[float] = []
    avg_acc: List[float] = []
    counts: List[int] = []

    for i in range(n_bins):
        left, right = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= left) & (conf <= right)
        else:
            mask = (conf >= left) & (conf < right)

        if not np.any(mask):
            continue

        xs.append(float((left + right) / 2.0))
        avg_conf.append(float(np.mean(conf[mask])))
        avg_acc.append(float(np.mean(y[mask])))
        counts.append(int(np.sum(mask)))

    return {"x": xs, "conf": avg_conf, "acc": avg_acc, "count": counts}


def build_dashboard_html(
    raw_scores: np.ndarray,
    labels: np.ndarray,
    calibrated_scores: np.ndarray,
    n_bins: int = 10,
    title: str = "Isotonic Calibration Dashboard",
) -> str:
    """
    Build a single-page HTML dashboard (Plotly JS via CDN).

    The page shows:
    - Reliability diagram: perfect diagonal (dotted), raw curve (red), calibrated curve (blue)
    - Histogram: distribution of confidence scores (raw + calibrated)
    """
    raw_bins = _reliability_bins(raw_scores, labels, n_bins=n_bins)
    cal_bins = _reliability_bins(calibrated_scores, labels, n_bins=n_bins)

    raw_ece = expected_calibration_error(raw_scores, labels, n_bins=n_bins)
    cal_ece = expected_calibration_error(calibrated_scores, labels, n_bins=n_bins)

    payload = {
        "raw": raw_bins,
        "cal": cal_bins,
        "raw_scores": raw_scores.tolist(),
        "cal_scores": calibrated_scores.tolist(),
        "labels": labels.astype(int).tolist(),
        "n_bins": int(n_bins),
        "raw_ece": float(raw_ece),
        "cal_ece": float(cal_ece),
        "title": title,
    }

    # NOTE: We keep everything in a single HTML string so the server can be purely in-memory.
    return f"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>{title}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
      body {{
        font-family: Arial, sans-serif;
        margin: 0;
        padding: 16px;
        background: #0b1220;
        color: #e5e7eb;
      }}
      .card {{
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 16px;
      }}
      .row {{
        display: flex;
        gap: 16px;
        flex-wrap: wrap;
      }}
      .stat {{
        padding: 10px 12px;
        border-radius: 8px;
        border: 1px solid #1f2937;
        background: #0b1220;
        min-width: 220px;
      }}
      .muted {{
        color: #94a3b8;
        font-size: 12px;
      }}
      #curve {{
        width: 100%;
        height: 520px;
      }}
      #hist {{
        width: 100%;
        height: 260px;
      }}
      a {{ color: #93c5fd; }}
      code {{
        background: #0b1220;
        padding: 2px 6px;
        border-radius: 6px;
        border: 1px solid #1f2937;
      }}
    </style>
  </head>
  <body>
    <div class="card">
      <h2 style="margin: 0 0 8px 0;">{title}</h2>
      <div class="muted">
        Reliability diagram + histogram for confidence calibration using isotonic regression.
      </div>
      <div class="row" style="margin-top: 12px;">
        <div class="stat">
          <div class="muted">Bins (M)</div>
          <div style="font-size: 18px;"><b id="bins"></b></div>
        </div>
        <div class="stat">
          <div class="muted">ECE (Before / Raw)</div>
          <div style="font-size: 18px;"><b id="ece_raw"></b></div>
        </div>
        <div class="stat">
          <div class="muted">ECE (After / Calibrated)</div>
          <div style="font-size: 18px;"><b id="ece_cal"></b></div>
        </div>
        <div class="stat">
          <div class="muted">N points</div>
          <div style="font-size: 18px;"><b id="n"></b></div>
        </div>
      </div>
    </div>

    <div class="card">
      <div id="curve"></div>
    </div>
    <div class="card">
      <div id="hist"></div>
      <div class="muted">
        Histogram shows confidence distribution. Raw (red) and calibrated (blue) are overlaid.
      </div>
    </div>

    <script>
      const payload = {json.dumps(payload)};

      document.getElementById("bins").textContent = payload.n_bins;
      document.getElementById("ece_raw").textContent = payload.raw_ece.toFixed(4);
      document.getElementById("ece_cal").textContent = payload.cal_ece.toFixed(4);
      document.getElementById("n").textContent = payload.labels.length;

      // Reliability diagram
      const diag = {{
        x: [0, 1],
        y: [0, 1],
        mode: "lines",
        name: "Perfect calibration",
        line: {{ color: "#9ca3af", width: 2, dash: "dot" }},
        hoverinfo: "skip",
      }};

      const raw = {{
        x: payload.raw.conf,
        y: payload.raw.acc,
        mode: "lines+markers",
        name: "Raw (LLM)",
        line: {{ color: "#ef4444", width: 3 }},
        marker: {{ size: 7, color: "#ef4444" }},
      }};

      const cal = {{
        x: payload.cal.conf,
        y: payload.cal.acc,
        mode: "lines+markers",
        name: "Calibrated (Isotonic)",
        line: {{ color: "#3b82f6", width: 3 }},
        marker: {{ size: 7, color: "#3b82f6" }},
      }};

      const curveLayout = {{
        title: "Reliability Diagram",
        paper_bgcolor: "#111827",
        plot_bgcolor: "#0b1220",
        font: {{ color: "#e5e7eb" }},
        xaxis: {{
          title: "Predicted confidence",
          range: [0, 1],
          gridcolor: "#1f2937",
          zerolinecolor: "#1f2937",
        }},
        yaxis: {{
          title: "Empirical accuracy",
          range: [0, 1],
          gridcolor: "#1f2937",
          zerolinecolor: "#1f2937",
        }},
        legend: {{ orientation: "h", x: 0, y: -0.2 }},
        margin: {{ l: 70, r: 20, t: 60, b: 60 }},
      }};

      Plotly.newPlot("curve", [diag, raw, cal], curveLayout, {{displayModeBar: true}});

      // Histogram (raw and calibrated confidence distributions)
      const histRaw = {{
        x: payload.raw_scores,
        type: "histogram",
        name: "Raw confidence",
        marker: {{ color: "#ef4444" }},
        opacity: 0.55,
        nbinsx: payload.n_bins * 2
      }};
      const histCal = {{
        x: payload.cal_scores,
        type: "histogram",
        name: "Calibrated confidence",
        marker: {{ color: "#3b82f6" }},
        opacity: 0.55,
        nbinsx: payload.n_bins * 2
      }};

      const histLayout = {{
        title: "Confidence Distribution",
        barmode: "overlay",
        paper_bgcolor: "#111827",
        plot_bgcolor: "#0b1220",
        font: {{ color: "#e5e7eb" }},
        xaxis: {{
          title: "Confidence",
          range: [0, 1],
          gridcolor: "#1f2937",
          zerolinecolor: "#1f2937",
        }},
        yaxis: {{
          title: "Count",
          gridcolor: "#1f2937",
          zerolinecolor: "#1f2937",
        }},
        legend: {{ orientation: "h", x: 0, y: -0.2 }},
        margin: {{ l: 70, r: 20, t: 60, b: 60 }},
      }};

      Plotly.newPlot("hist", [histRaw, histCal], histLayout, {{displayModeBar: true}});
    </script>
  </body>
</html>
"""


def serve_dashboard(
    raw_scores: np.ndarray,
    labels: np.ndarray,
    calibrated_scores: np.ndarray,
    n_bins: int = 10,
    title: str = "Isotonic Calibration Dashboard",
    dashboard_path: Optional[str] = None,
) -> str:
    """
    Save the dashboard as an HTML file.

    Args:
        raw_scores: Raw confidence scores
        labels: Binary labels (1 for correct, 0 for incorrect)
        calibrated_scores: Calibrated confidence scores
        n_bins: Number of bins for ECE calculation
        title: Dashboard title
        dashboard_path: Path to save the HTML file. If None, uses a default name.

    Returns:
        Path to the saved HTML file.
    """
    html = build_dashboard_html(
        raw_scores=raw_scores,
        labels=labels,
        calibrated_scores=calibrated_scores,
        n_bins=n_bins,
        title=title,
    )

    if dashboard_path is None:
        dashboard_path = "calibration_dashboard.html"
    
    # Ensure directory exists
    dir_path = os.path.dirname(dashboard_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    
    with open(dashboard_path, "w", encoding="utf-8") as f:
        f.write(html)
    
    print(f"Saved calibration dashboard to: {dashboard_path}")
    return dashboard_path


def load_experiment_results(pkl_path: str) -> ExperimentResults:
    """Load an `ExperimentResults` object saved by the baseline experiment runner."""
    from tre.extraction.results import ExperimentResults
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, ExperimentResults):
        raise TypeError(f"Expected ExperimentResults, got {type(obj)} from {pkl_path}")
    return obj


def calibrate_isotonic_from_train_test(
    train: Union['ExperimentResults', Sequence['DocumentResult']],
    test: Union['ExperimentResults', Sequence['DocumentResult']],

    n_bins: int = 10,
    ignore_gold_unknown: bool = True,
    save_model_path: str = "BaseLine/isotonic_calibrator.pkl",
    dashboard: bool = True,
    dashboard_path: Optional[str] = None,
    subset: Literal["direct_predictions", "predicted_tlinks", "all_with_confidence"] = "direct_predictions",
) -> Dict[str, float]:
    """
    End-to-end calibration routine:
    - extract calibration data from train/test sets
    - fit isotonic regressor on train
    - compute and print ECE before/after on test
    - optionally save dashboard HTML file for test set

    Args:
        train/test: either ExperimentResults or list of DocumentResult objects.
        n_bins: bins for ECE and reliability diagram (default: 10).
        ignore_gold_unknown: if True, exclude gold UNKNOWN examples.
        save_model_path: where to persist the calibrator for later inference.
        dashboard: if True, save the dashboard HTML file.
        dashboard_path: Path to save the dashboard HTML file. If None, uses a default name based on save_model_path.
        subset: which predictions to use for calibration (default: "direct_predictions").
            Use "predicted_tlinks" for closure mode to include inferred predictions.

    Returns:
        Dict with ECE metrics on the test set.
    """
    from tre.extraction.results import ExperimentResults
    train_docs = list(train.doc_results.values()) if isinstance(train, ExperimentResults) else list(train)
    test_docs = list(test.doc_results.values()) if isinstance(test, ExperimentResults) else list(test)

    train_ds = extract_calibration_dataset(
        train_docs, subset=subset, ignore_gold_unknown=ignore_gold_unknown
    )
    test_ds = extract_calibration_dataset(
        test_docs, subset=subset, ignore_gold_unknown=ignore_gold_unknown
    )

    if train_ds.raw_scores.size == 0:
        raise ValueError("No calibration points extracted from TRAIN set. (Are confidence_score values present?)")
    if test_ds.raw_scores.size == 0:
        raise ValueError("No calibration points extracted from TEST set. (Are confidence_score values present?)")

    reg = fit_isotonic_regressor(train_ds.raw_scores, train_ds.labels)
    save_calibrator(reg, save_model_path)
    print(f"Saved isotonic calibrator to: {save_model_path}")

    raw_test = np.clip(test_ds.raw_scores, 0.0, 1.0)
    cal_test = np.clip(reg.predict(raw_test), 0.0, 1.0)

    ece_raw = expected_calibration_error(raw_test, test_ds.labels, n_bins=n_bins)
    ece_cal = expected_calibration_error(cal_test, test_ds.labels, n_bins=n_bins)

    print("=" * 80)
    print("Calibration Evaluation (TEST)")
    print("=" * 80)
    print(f"Points: {len(raw_test)} | Bins: {n_bins}")
    print(f"ECE Before (Raw):       {ece_raw:.6f}")
    print(f"ECE After  (Calibrated): {ece_cal:.6f}")

    dashboard_file = None
    if dashboard:
        if dashboard_path is None:
            # Generate dashboard path from model path
            base_path = os.path.splitext(save_model_path)[0]
            dashboard_path = f"{base_path}_dashboard.html"
        dashboard_file = serve_dashboard(
            raw_scores=raw_test,
            labels=test_ds.labels,
            calibrated_scores=cal_test,
            n_bins=n_bins,
            title="Isotonic Calibration Dashboard (TEST)",
            dashboard_path=dashboard_path,
        )

    result = {"ece_raw": float(ece_raw), "ece_calibrated": float(ece_cal)}
    if dashboard_file:
        result["dashboard_path"] = dashboard_file
    return result


if __name__ == "__main__":
    # Example usage (edit paths to match your results files):
    #
    # train_results = load_experiment_results(r"BaseLine/results/tlinks_extraction_results/....pkl")
    # test_results  = load_experiment_results(r"BaseLine/results/tlinks_extraction_results/....pkl")
    #
    # calibrate_isotonic_from_train_test(
    #     train=train_results,
    #     test=test_results,
    #     subset="direct_predictions",
    #     n_bins=10,
    #     ignore_gold_unknown=True,
    #     save_model_path="BaseLine/isotonic_calibrator.pkl",
    #     dashboard=True,
    # )
    pass

