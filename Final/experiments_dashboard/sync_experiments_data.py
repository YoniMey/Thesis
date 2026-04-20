from __future__ import annotations

import json
import os
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = ROOT / "experiments_dashboard" / "src" / "data" / "realData.generated.json"
DETAIL_DIR = ROOT / "experiments_dashboard" / "public" / "data" / "details"


def _long_path(path: Path) -> str:
    """Return a path string that bypasses Windows' MAX_PATH (260) limit."""
    abs_path = os.path.abspath(str(path))
    if sys.platform == "win32" and not abs_path.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_path
    return abs_path


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(_long_path(path), "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:
        print(f"  [warn] failed to load {path}: {exc}", file=sys.stderr)
        return None


def _metric_block(metrics: dict[str, Any]) -> dict[str, Any]:
    return metrics.get("variants", {}).get("included") or metrics or {}


def _extract_variant(metrics: dict[str, Any], variant: str) -> dict[str, Any] | None:
    """Extract a specific metric variant (included/excluded) if available."""
    variants = metrics.get("variants", {})
    if not isinstance(variants, dict):
        return None
    v = variants.get(variant)
    if not isinstance(v, dict):
        return None
    return {
        "accuracy": v.get("accuracy"),
        "f1Macro": v.get("f1Macro") or v.get("f1_macro"),
        "f1Micro": v.get("f1Micro") or v.get("f1_micro"),
        "precisionMacro": v.get("precisionMacro") or v.get("precision_macro"),
        "precisionMicro": v.get("precisionMicro") or v.get("precision_micro"),
        "recallMacro": v.get("recallMacro") or v.get("recall_macro"),
        "recallMicro": v.get("recallMicro") or v.get("recall_micro"),
        "perClassMetrics": _to_per_class_rows(
            v.get("perClassMetrics") or v.get("per_relation")
        ),
    }


def _extract_both_variants(
    metrics_source: dict[str, Any],
) -> dict[str, Any] | None:
    """Extract both included/excluded variants as a dict, or None if unavailable."""
    included = _extract_variant(metrics_source, "included")
    excluded = _extract_variant(metrics_source, "excluded")
    if included is None and excluded is None:
        return None
    result: dict[str, Any] = {}
    if included is not None:
        result["included"] = included
    if excluded is not None:
        result["excluded"] = excluded
    return result


def _to_per_class_rows(per_class: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(per_class, dict):
        return []

    rows: list[dict[str, Any]] = []
    for relation, values in per_class.items():
        if not isinstance(values, dict):
            continue
        rows.append(
            {
                "relation": relation,
                "precision": values.get("p"),
                "recall": values.get("r"),
                "f1": values.get("f1"),
                "support": values.get("support"),
            }
        )
    return rows


def _sum_matrix(matrix: list[list[Any]] | None) -> int:
    if not isinstance(matrix, list):
        return 0
    total = 0
    for row in matrix:
        if not isinstance(row, list):
            continue
        for value in row:
            if isinstance(value, (int, float)):
                total += int(value)
    return total


def _diag_sum(matrix: list[list[Any]] | None) -> int:
    if not isinstance(matrix, list):
        return 0
    total = 0
    for i, row in enumerate(matrix):
        if not isinstance(row, list) or i >= len(row):
            continue
        value = row[i]
        if isinstance(value, (int, float)):
            total += int(value)
    return total


def _unknown_percent(matrix: list[list[Any]], labels: list[str]) -> float | None:
    if not matrix or not labels:
        return None

    unknown_idx = None
    for idx, label in enumerate(labels):
        if "UNKNOWN" in label.upper() or "VAGUE" in label.upper():
            unknown_idx = idx
            break

    if unknown_idx is None:
        return None

    total = _sum_matrix(matrix)
    if total == 0:
        return None

    predicted_unknown = 0
    for row in matrix:
        if isinstance(row, list) and unknown_idx < len(row):
            value = row[unknown_idx]
            if isinstance(value, (int, float)):
                predicted_unknown += int(value)

    return (predicted_unknown / total) * 100.0


def _normalize_document(doc: dict[str, Any]) -> dict[str, Any]:
    doc_metrics = doc.get("metrics", {})
    metrics = _metric_block(doc_metrics)
    matrix = doc.get("confusionMatrix")
    if not matrix:
        matrix = doc.get("view_data", {}).get("all_pairs", {}).get("confusionMatrix")

    total = _sum_matrix(matrix)
    correct = _diag_sum(matrix)

    f1_macro = metrics.get("f1Macro") or metrics.get("f1_macro")

    result: dict[str, Any] = {
        "name": doc.get("name"),
        "accuracy": metrics.get("accuracy"),
        "f1Macro": f1_macro,
        "pairsCorrect": correct,
        "pairsWrong": max(total - correct, 0),
    }

    # Include both metric variants when available
    variants = _extract_both_variants(doc_metrics)
    if variants is not None:
        result["variants"] = variants

    return result


def _normalize_run(raw: dict[str, Any], source: Path) -> dict[str, Any]:
    global_metrics = raw.get("globalMetrics", {})
    views = global_metrics.get("views", {}) or {}
    all_pairs = views.get("all_pairs", {}) if isinstance(views, dict) else {}

    metrics_source = all_pairs if all_pairs else global_metrics
    metrics = _metric_block(metrics_source)

    matrix = metrics_source.get("confusionMatrix") or global_metrics.get("confusionMatrix") or []
    labels = metrics_source.get("relationLabels") or global_metrics.get("relationLabels") or []
    per_class_rows = _to_per_class_rows(metrics.get("perClassMetrics"))

    documents_raw = raw.get("documents", []) if isinstance(raw.get("documents", []), list) else []
    documents = [_normalize_document(doc) for doc in documents_raw]

    contradiction_total = 0
    changed_total = 0
    iteration_values: list[float] = []
    all_run_pairs: list[dict[str, Any]] = []
    for doc in documents_raw:
        run_data = doc.get("run_data", {}) if isinstance(doc, dict) else {}
        contradiction_total += int(run_data.get("contradiction_counter", 0) or 0)
        iteration_value = run_data.get("number_of_iterations")
        if isinstance(iteration_value, (int, float)):
            iteration_values.append(float(iteration_value))
        doc_pairs = doc.get("pairs", []) if isinstance(doc, dict) else []
        if isinstance(doc_pairs, list):
            all_run_pairs.extend(doc_pairs)
            for p in doc_pairs:
                dr = p.get("directRelation")
                cr = p.get("correctedRelation")
                if dr is not None and cr is not None and dr != cr:
                    changed_total += 1

    avg_iterations = None
    if iteration_values:
        avg_iterations = round(sum(iteration_values) / len(iteration_values), 2)

    model_name = raw.get("modelName")
    source_text = str(source).lower()
    # "pairs" runs are batch-mode predictions; "_batch" runs are also batch mode.
    # Everything else (iterative closure) is "closure".
    run_mode = "batch" if ("_batch" in source_text or "pairs" in source_text) else "closure"

    # Build confidence reliability bins from pairs.
    raw_reliability, raw_ece = _build_reliability_from_pairs(all_run_pairs, "confidenceScore")

    # For calibrated bins, only use directly-predicted pairs — those that carry a
    # raw confidenceScore from the LLM.  Closure-inferred TLinks have a spurious
    # calibratedConfidenceScore of 0.0 (the default returned by TlinkClosure when
    # no confidence was ever set for that pair), which would pollute the chart with
    # meaningless zeros.  Filtering on confidenceScore != None selects exactly the
    # pairs that were directly classified by the LLM.
    direct_pairs = [
        p for p in all_run_pairs
        if _normalize_confidence(p.get("confidenceScore")) is not None
    ]
    cal_reliability, cal_ece = _build_reliability_from_pairs(direct_pairs, "calibratedConfidenceScore")

    # Fallback: if direct pairs exist but none have calibratedConfidenceScore stored
    # (e.g. exp4 raw/post-hoc runs where calibration was not applied during the
    # experiment), load the saved calibrator from disk and compute it now.
    if cal_ece is None and direct_pairs:
        calibrator = _load_isotonic_calibrator(model_name or "", run_mode)
        if calibrator is not None:
            fallback_pairs = _build_calibrated_pairs_from_calibrator(direct_pairs, calibrator)
            if fallback_pairs:
                cal_reliability, cal_ece = _build_reliability_from_pairs(
                    fallback_pairs, "calibratedConfidenceScore"
                )
    metadata = {
        "model": model_name,
        "dataset": "TimebankNT Start Point",
        "split": "test" if (global_metrics.get("totalDocs") or 0) > 10 else "val",
        "mode": run_mode,
        "totalDocs": global_metrics.get("totalDocs") or len(documents),
        "durationSeconds": global_metrics.get("totalTime"),
        "llmCalls": global_metrics.get("totalLLMCalls"),
        "tokensIn": global_metrics.get("totalTokensIn"),
        "tokensOut": global_metrics.get("totalTokensOut"),
        "totalPairs": _sum_matrix(matrix),
    }

    forced_vague_percent = _unknown_percent(matrix, labels)

    return {
        "id": raw.get("id") or source.stem,
        "model": model_name,
        "mode": run_mode,
        "onlyKnownPairs": bool(raw.get("onlyKnownPairs", False)),
        "metadata": metadata,
        "globalMetrics": {
            "accuracy": metrics.get("accuracy"),
            "f1Micro": metrics.get("f1Micro"),
            "f1Macro": metrics.get("f1Macro"),
            "precisionMacro": metrics.get("precisionMacro"),
            "precisionMicro": metrics.get("precisionMicro"),
            "recallMacro": metrics.get("recallMacro"),
            "recallMicro": metrics.get("recallMicro"),
            "perClassMetrics": per_class_rows,
            "confusionMatrix": matrix,
            "confusionLabels": labels,
            "totalPairs": _sum_matrix(matrix),
            # Always take variants from globalMetrics (top-level), not from a
            # view (all_pairs). Views carry stale variant data when metrics are
            # recomputed without re-running _compute_global_view_data().
            "variants": _extract_both_variants(global_metrics),
        },
        "documents": documents,
        "confidence": {
            "raw": {"bins": raw_reliability or [], "ece": raw_ece},
            "calibrated": {"bins": cal_reliability or [], "ece": cal_ece},
        },
        "contradictions": contradiction_total if contradiction_total > 0 else None,
        "iterations": avg_iterations,
        "changedRelations": changed_total if changed_total > 0 else None,
        "forcedVaguePercent": forced_vague_percent,
        "sourcePath": str(source.relative_to(ROOT)).replace("\\", "/"),
    }


def _normalize_detail_pair(pair: dict[str, Any]) -> dict[str, Any]:
    """Normalize a single pair for the detail export."""
    return {
        "id": pair.get("id"),
        "entity1": pair.get("entity1"),
        "entity2": pair.get("entity2"),
        "goldRelation": pair.get("goldRelation"),
        "predRelation": pair.get("predRelation"),
        "correctedRelation": pair.get("correctedRelation"),
        "directRelation": pair.get("directRelation"),
        "sourceGroups": pair.get("sourceGroups", []),
        "explanation": pair.get("explanation"),
        "confidenceScore": pair.get("confidenceScore"),
        "calibratedConfidenceScore": pair.get("calibratedConfidenceScore"),
    }


def _normalize_detail_document(doc: dict[str, Any]) -> dict[str, Any]:
    """Normalize a document for the detail export (full data including pairs)."""
    doc_metrics = doc.get("metrics", {})
    view_data_raw = doc.get("view_data", {})

    # Extract per-view metrics with variants
    view_data: dict[str, Any] = {}
    for view_key, view_val in (view_data_raw or {}).items():
        if not isinstance(view_val, dict):
            continue
        view_data[view_key] = {
            "confusionMatrix": view_val.get("confusionMatrix"),
            "relationLabels": view_val.get("relationLabels"),
            "variants": _extract_both_variants(view_val),
        }

    pairs_raw = doc.get("pairs", [])
    pairs = [_normalize_detail_pair(p) for p in (pairs_raw if isinstance(pairs_raw, list) else [])]

    run_data = doc.get("run_data", {}) if isinstance(doc.get("run_data"), dict) else {}
    unique_responses = run_data.get("unique_responses") if isinstance(run_data, dict) else None
    if not isinstance(unique_responses, list):
        unique_responses = []

    return {
        "name": doc.get("name"),
        "id": doc.get("id"),
        "textContent": doc.get("text_content"),
        "markedText": doc.get("marked_text"),
        "metrics": {
            "accuracy": _metric_block(doc_metrics).get("accuracy"),
            "f1Macro": _metric_block(doc_metrics).get("f1Macro") or _metric_block(doc_metrics).get("f1_macro"),
            "variants": _extract_both_variants(doc_metrics),
        },
        "confusionMatrix": doc.get("confusionMatrix"),
        "relationLabels": doc.get("relationLabels"),
        "viewData": view_data,
        "pairs": pairs,
        "runData": {
            "contradictions": int(run_data.get("contradiction_counter", 0) or 0),
            "iterations": run_data.get("number_of_iterations"),
            "uniqueResponses": unique_responses,
        },
    }


def _export_run_detail(
    raw: dict[str, Any], run_id: str, detail_dir: Path
) -> str | None:
    """Export a detail JSON file for a single run. Returns the filename."""
    documents_raw = raw.get("documents", [])
    if not isinstance(documents_raw, list) or not documents_raw:
        return None

    detail_docs = [_normalize_detail_document(doc) for doc in documents_raw]

    # Create a safe filename from run_id
    safe_name = re.sub(r"[^\w\-.]", "_", run_id)
    filename = f"{safe_name}.json"
    filepath = detail_dir / filename

    detail_dir.mkdir(parents=True, exist_ok=True)
    filepath.write_text(json.dumps({"documents": detail_docs}, indent=None), encoding="utf-8")
    return filename


def _collect_json(paths: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    runs: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(paths):
        raw = _load_json(path)
        if not isinstance(raw, dict):
            continue
        runs.append((path, raw))
    return runs


def _normalize_confidence(value: Any) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    score = float(value)
    if score > 1.0:
        score = score / 100.0
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score


def _build_reliability_from_pairs(pairs: list[dict[str, Any]], score_key: str) -> tuple[list[dict[str, Any]], float | None]:
    buckets = [{"sum_conf": 0.0, "sum_acc": 0.0, "count": 0} for _ in range(10)]

    for pair in pairs:
        score = _normalize_confidence(pair.get(score_key))
        gold = pair.get("goldRelation")
        pred = pair.get("predRelation")
        if score is None or not isinstance(gold, str) or not isinstance(pred, str):
            continue

        idx = min(9, max(0, int(score * 10)))
        is_correct = 1.0 if gold == pred else 0.0
        buckets[idx]["sum_conf"] += score
        buckets[idx]["sum_acc"] += is_correct
        buckets[idx]["count"] += 1

    reliability: list[dict[str, Any]] = []
    total_count = 0
    weighted_abs_diff = 0.0

    for idx, bucket in enumerate(buckets):
        count = bucket["count"]
        lo = idx / 10.0
        hi = (idx + 1) / 10.0
        range_label = f"{lo:.1f}\u2013{hi:.1f}"

        if count == 0:
            reliability.append(
                {
                    "bin": idx,
                    "range": range_label,
                    "avgConfidence": (idx + 0.5) / 10.0,
                    "avgAccuracy": 0.0,
                    "accuracy": 0.0,
                    "correct": 0,
                    "wrong": 0,
                    "count": 0,
                }
            )
            continue

        avg_conf = bucket["sum_conf"] / count
        avg_acc = bucket["sum_acc"] / count
        correct = int(bucket["sum_acc"])
        reliability.append(
            {
                "bin": idx,
                "range": range_label,
                "avgConfidence": avg_conf,
                "avgAccuracy": avg_acc,
                "accuracy": avg_acc,
                "correct": correct,
                "wrong": count - correct,
                "count": count,
            }
        )
        total_count += count
        weighted_abs_diff += abs(avg_acc - avg_conf) * count

    ece = (weighted_abs_diff / total_count) if total_count > 0 else None
    return reliability, ece


def _load_isotonic_calibrator(model: str, mode: str) -> Any | None:
    # Build candidate filenames in priority order.  New calibrators use explicit
    # _batch/_closure suffixes; old ones used no suffix or _closure suffix.
    suffixes = ["_closure"] if mode == "closure" else ["_batch", ""]
    filenames = [f"isotonic_calibrator_{model}{s}.pkl" for s in suffixes]

    search_dirs = [
        ROOT / "experiments" / "calibrations",
        ROOT / "calibrations",
        ROOT / "calibrations" / "old",
        ROOT / "BaseLine",
    ]

    candidates = [d / fn for d in search_dirs for fn in filenames]

    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            with candidate.open("rb") as handle:
                calibrator = pickle.load(handle)
            if hasattr(calibrator, "transform"):
                return calibrator
        except Exception:
            continue

    return None


def _build_calibrated_pairs_from_calibrator(
    pairs: list[dict[str, Any]], calibrator: Any
) -> list[dict[str, Any]]:
    rows: list[tuple[dict[str, Any], float]] = []
    for pair in pairs:
        score = _normalize_confidence(pair.get("confidenceScore"))
        gold = pair.get("goldRelation")
        pred = pair.get("predRelation")
        if score is None or not isinstance(gold, str) or not isinstance(pred, str):
            continue
        rows.append((pair, score))

    if not rows:
        return []

    raw_scores = [score for _, score in rows]
    try:
        transformed = calibrator.transform(raw_scores)
    except Exception:
        return []

    calibrated_pairs: list[dict[str, Any]] = []
    for (pair, _), calibrated in zip(rows, transformed):
        calibrated_pairs.append(
            {
                "goldRelation": pair.get("goldRelation"),
                "predRelation": pair.get("predRelation"),
                "calibratedConfidenceScore": float(calibrated),
            }
        )

    return calibrated_pairs


def _build_exp2_data(exp2_collected: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    calibrators: list[dict[str, Any]] = []

    for path, raw in exp2_collected:
        documents = raw.get("documents", []) if isinstance(raw.get("documents"), list) else []
        pairs: list[dict[str, Any]] = []
        for doc in documents:
            doc_pairs = doc.get("pairs", []) if isinstance(doc, dict) else []
            if isinstance(doc_pairs, list):
                pairs.extend(doc_pairs)

        reliability_before, ece_before = _build_reliability_from_pairs(pairs, "confidenceScore")
        reliability_after, ece_after = _build_reliability_from_pairs(pairs, "calibratedConfidenceScore")

        source_text = str(path).lower()
        mode = "batch" if "_batch" in source_text else "closure"
        model_name = raw.get("modelName") or path.stem

        if ece_after is None:
            calibrator = _load_isotonic_calibrator(model_name, mode)
            if calibrator is not None:
                fallback_pairs = _build_calibrated_pairs_from_calibrator(pairs, calibrator)
                if fallback_pairs:
                    reliability_after, ece_after = _build_reliability_from_pairs(
                        fallback_pairs, "calibratedConfidenceScore"
                    )

        if ece_after is None:
            ece_after = ece_before
            reliability_after = reliability_before

        calibrators.append(
            {
                "model": model_name,
                "mode": mode,
                "eceBefore": ece_before,
                "eceAfter": ece_after,
                "reliabilityBefore": reliability_before,
                "reliabilityAfter": reliability_after,
            }
        )

    calibrators.sort(key=lambda item: ((item.get("model") or ""), item.get("mode") != "batch"))

    ece_reduction_values = []
    for cal in calibrators:
        b = cal.get("eceBefore")
        a = cal.get("eceAfter")
        if isinstance(b, (int, float)) and isinstance(a, (int, float)) and b > 0:
            ece_reduction_values.append(1.0 - (a / b))

    avg_reduction = sum(ece_reduction_values) / len(ece_reduction_values) if ece_reduction_values else None

    test_corr_values = []
    for _, raw in exp2_collected:
        corr = raw.get("globalMetrics", {}).get("distanceAnalysis", {}).get("pointBiserial")
        if isinstance(corr, (int, float)):
            test_corr_values.append(float(corr))

    confidence_vs_correctness = (
        sum(test_corr_values) / len(test_corr_values) if test_corr_values else None
    )

    return {
        "calibrators": calibrators,
        "testCorrelation": {
            "confidenceVsCorrectness": confidence_vs_correctness,
            "calibrationGain": avg_reduction,
        },
    }


def _parse_correlation_report(report_path: Path) -> list[dict[str, Any]] | None:
    """Parse correlation_report.txt into a list of feature dicts for exp1a."""
    try:
        text = report_path.read_text(encoding="utf-8")
    except Exception:
        return None

    lines = text.splitlines()

    # Extract total features count for Bonferroni threshold
    total_features = None
    for line in lines:
        if line.startswith("Total features analyzed:"):
            total_features = int(line.split(":")[1].strip())
            break
    if total_features is None:
        return None

    bonferroni_threshold = 0.05 / total_features

    # Parse "Top 25 Features by Spearman |rho|" section
    all_features: dict[str, dict[str, Any]] = {}
    in_top_section = False
    for line in lines:
        if "Top" in line and "Spearman" in line:
            in_top_section = True
            continue
        if in_top_section and line.startswith("---"):
            if "Selected" in line:
                break
            continue
        if in_top_section and line.strip() == "":
            continue
        if in_top_section and line.startswith("Feature"):
            continue
        if in_top_section:
            parts = line.split()
            if len(parts) >= 3:
                name = parts[0]
                try:
                    spearman_rho = float(parts[1])
                    p_value = float(parts[2])
                except ValueError:
                    continue
                passed = p_value < bonferroni_threshold
                all_features[name] = {
                    "name": name,
                    "spearmanRho": spearman_rho,
                    "pValue": p_value,
                    "bonferroniThreshold": bonferroni_threshold,
                    "passedBonferroni": passed,
                    "miScore": 0.0,
                    "miRank": 0,
                    "selected": False,
                }

    # Parse "Selected Features (ranked by Mutual Information)" section
    in_selected_section = False
    mi_rank = 0
    for line in lines:
        if "Selected Features" in line and "Mutual Information" in line:
            in_selected_section = True
            continue
        if in_selected_section and (line.startswith("---") or line.startswith("Feature")):
            continue
        if in_selected_section and line.strip() == "":
            continue
        if in_selected_section and line.startswith("---"):
            break
        if in_selected_section:
            # Check for section end
            if line.startswith("\n") or "Difficulty by Relation" in line:
                break
            parts = line.split()
            if len(parts) >= 2:
                name = parts[0]
                try:
                    mi_score = float(parts[1])
                except ValueError:
                    continue
                mi_rank += 1
                if name in all_features:
                    all_features[name]["miScore"] = mi_score
                    all_features[name]["miRank"] = mi_rank
                    all_features[name]["selected"] = True

    return list(all_features.values()) if all_features else None


def _build_exp1a_data() -> dict[str, Any] | None:
    """Build exp1a dashboard data from difficulty scores results."""
    difficulty_dir = ROOT / "experiments" / "results" / "difficulty_scores"
    report_path = difficulty_dir / "correlation_report.txt"
    regressor_path = difficulty_dir / "structural_regressor.pkl"

    # 1. Parse features from correlation report
    features = _parse_correlation_report(report_path)
    if features is None:
        return None

    # 2. Try to load regressor, dataset, and compute predictions
    test_results: dict[str, Any] | None = None
    try:
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from tre.utils.data_utils import load_dataset, split_dataset
        from tre.difficulty.pair.difficulty_regressor import DifficultyRegressor
        from tre.difficulty.pair.analysis import build_feature_difficulty_matrix
        from tre.difficulty.pair.difficulty_scorer import load_difficulty_scores

        # Load difficulty scores from pickle (preserves exact tuple keys)
        scores_pkl_path = difficulty_dir / "difficulty_scores.pkl"
        difficulty_scores = load_difficulty_scores(str(scores_pkl_path))

        # Load dataset and split — difficulty scores cover val docs
        docs = load_dataset()
        splits = split_dataset(docs)

        # Try val docs first (where difficulty scores were computed),
        # then fall back to all docs if no pairs match
        for split_name in ("val", "big_test", "small_test"):
            candidate_docs = splits.get(split_name, [])
            feature_df, difficulty_series = build_feature_difficulty_matrix(
                candidate_docs, difficulty_scores
            )
            if len(feature_df) > 0:
                break

        if len(feature_df) == 0:
            # Last resort: try all docs
            all_docs = list(docs.values()) if isinstance(docs, dict) else docs
            feature_df, difficulty_series = build_feature_difficulty_matrix(
                all_docs, difficulty_scores
            )

        if len(feature_df) == 0:
            raise ValueError("No pairs matched between dataset and difficulty scores")

        # Load regressor and evaluate
        regressor = DifficultyRegressor.load_model(str(regressor_path))
        metrics = regressor.evaluate(feature_df, difficulty_series)
        predictions = regressor.predict(feature_df)

        # Build predicted vs actual array (sample if too many points)
        pairs = list(zip(difficulty_series.values, predictions))
        if len(pairs) > 2000:
            import random as _rng
            _rng.seed(42)
            pairs = _rng.sample(pairs, 2000)

        predicted_vs_actual = [
            {"actual": round(float(a), 4), "predicted": round(float(p), 4)}
            for a, p in pairs
        ]

        import math
        test_results = {
            "mae": float(metrics["mae"]),
            "rmse": math.sqrt(float(metrics["mse"])),
            "spearmanCorrelation": float(metrics["spearman_rho"]),
            "r2": float(metrics["r2"]),
            "predictedVsActual": predicted_vs_actual,
        }
    except Exception as exc:
        import traceback
        print(f"Warning: could not compute exp1a test results: {exc}")
        traceback.print_exc()

    # 3. Fall back to metrics from combined_model.pt checkpoint
    if test_results is None:
        checkpoint_path = difficulty_dir / "combined_model.pt"
        try:
            import torch
            checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
            tm = checkpoint.get("test_metrics", {})
            import math
            test_results = {
                "mae": float(tm.get("mae", 0)),
                "rmse": math.sqrt(float(tm.get("mse", 0))),
                "spearmanCorrelation": float(tm.get("spearman_rho", 0)),
                "r2": float(tm.get("r2", 0)),
                "predictedVsActual": [],
            }
        except Exception as exc:
            print(f"Warning: could not load combined_model.pt metrics: {exc}")

    if test_results is None:
        # Return features-only with placeholder test results
        test_results = {
            "mae": 0,
            "rmse": 0,
            "spearmanCorrelation": 0,
            "r2": 0,
            "predictedVsActual": [],
        }

    return {
        "features": features,
        "testResults": test_results,
    }


def build_payload() -> dict[str, Any]:
    exp2_files = list((ROOT / "experiments" / "results" / "calibration_runs").glob("**/*calibration_test*.json"))
    exp3_files = list((ROOT / "experiments" / "results" / "exp3_conflict_resolution").glob("**/*.json"))
    # Skip *_old archives (file or folder) — superseded by current recomputed runs.
    # Including them produces duplicate dashboard entries.
    exp4_files = [
        p for p in (ROOT / "experiments" / "results" / "exp4_baseline_pairs").glob("**/*.json")
        if not p.stem.endswith("_old") and not any(part.endswith("_old") for part in p.parts)
    ]
    exp5_files = list((ROOT / "experiments" / "results" / "exp5_oracle").glob("**/*.json"))
    exp6_files = list((ROOT / "experiments" / "results" / "exp6_batch_mode").glob("**/*.json"))
    exp7_files = list((ROOT / "experiments" / "results" / "exp7_threshold_sweep").glob("**/*.json"))

    # Collect raw data alongside normalized runs for detail export
    exp2_collected = _collect_json(exp2_files)
    exp2_raw_runs = [(raw, _normalize_run(raw, path)) for path, raw in exp2_collected]
    exp2_runs = [run for _, run in exp2_raw_runs]
    exp2_data = _build_exp2_data(exp2_collected)

    exp3_collected = _collect_json(exp3_files)
    exp3_raw_runs = [(raw, _normalize_run(raw, path)) for path, raw in exp3_collected]
    exp3_runs = [run for _, run in exp3_raw_runs]

    exp4_collected = _collect_json(exp4_files)
    exp4_raw_runs = [(raw, _normalize_run(raw, path)) for path, raw in exp4_collected]
    exp4_runs = [run for _, run in exp4_raw_runs]

    exp5_collected = _collect_json(exp5_files)
    exp5_raw_runs = [(raw, _normalize_run(raw, path)) for path, raw in exp5_collected]

    oracle_run = None
    random_run = None
    for raw, run in exp5_raw_runs:
        tag = (raw.get("nameTag") or "").lower()
        if "oracle" in tag:
            oracle_run = run
            run["orderingMode"] = "oracle"
        elif "random" in tag:
            random_run = run
            run["orderingMode"] = "random"

    exp6_collected = _collect_json(exp6_files)
    exp6_raw_runs = [(raw, _normalize_run(raw, path)) for path, raw in exp6_collected]

    # Map exp6 nameTag → ordering mode. Preserves the canonical ordering of the
    # Comparison chart: connectivity, difficulty, proximity.
    exp6_mode_order = ["connectivity", "difficulty", "proximity"]
    exp6_runs_by_mode: dict[str, dict[str, Any]] = {}
    for raw, run in exp6_raw_runs:
        tag = (raw.get("nameTag") or "").lower()
        for mode in exp6_mode_order:
            if mode in tag:
                run["orderingMode"] = mode
                exp6_runs_by_mode[mode] = run
                break

    exp6_ordered_runs = [exp6_runs_by_mode[m] for m in exp6_mode_order if m in exp6_runs_by_mode]

    exp56_data = None
    if oracle_run is not None or random_run is not None or exp6_ordered_runs:
        exp56_data = {
            "oracleRun": oracle_run,
            "randomRun": random_run,
            "runs": exp6_ordered_runs,
        }

    # Exp 7 — threshold sweep. Extract the threshold from the nameTag or the
    # thresh_* parent folder, sort runs ascending.
    def _extract_threshold(raw: dict[str, Any], path: Path) -> float | None:
        tag = (raw.get("nameTag") or "").lower()
        m = re.search(r"thresh[_=]?([0-9]*\.?[0-9]+)", tag)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
        for part in path.parts:
            m = re.search(r"thresh[_=]?([0-9]*\.?[0-9]+)$", part.lower())
            if m:
                try:
                    return float(m.group(1))
                except ValueError:
                    pass
        return None

    exp7_collected = _collect_json(exp7_files)
    exp7_items: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for path, raw in exp7_collected:
        thr = _extract_threshold(raw, path)
        if thr is None:
            continue
        run = _normalize_run(raw, path)
        run["confidenceThreshold"] = thr
        exp7_items.append((thr, raw, run))
    exp7_items.sort(key=lambda item: item[0])

    exp7_raw_runs = [(raw, run) for _, raw, run in exp7_items]
    exp7_runs = [run for _, _, run in exp7_items]
    exp7_thresholds = [thr for thr, _, _ in exp7_items]

    exp7_data = None
    if exp7_runs:
        exp7_data = {
            "thresholds": exp7_thresholds,
            "runs": exp7_runs,
        }

    # Export detail files for all runs
    all_raw_run_pairs = exp2_raw_runs + exp3_raw_runs + exp4_raw_runs + exp5_raw_runs + exp6_raw_runs + exp7_raw_runs
    for raw, run in all_raw_run_pairs:
        run_id = run.get("id") or "unknown"
        detail_filename = _export_run_detail(raw, run_id, DETAIL_DIR)
        if detail_filename:
            run["detailFile"] = f"data/details/{detail_filename}"

    # Exact nameTag → strategy label. Avoids substring collisions (e.g. "ilp" ⊂ "ilp_confidence").
    nametag_to_strategy = {
        "exp3_ilp": "ILP",
        "exp3_ilp_confidence": "ILP + Confidence",
        "exp3_confidence": "Confidence Merge",
    }
    for raw, run in exp3_raw_runs:
        tag = raw.get("nameTag") or ""
        run["strategyLabel"] = nametag_to_strategy.get(tag, "Unknown")

        # In Exp 3 the solvers resolve all detected cycles, so the "unresolved
        # contradictions" counter ends at 0. The detected-cycle count lives in
        # solver_iterations (one increment per solver invocation). Naive/confidence
        # merge has no equivalent counter → stays None → UI shows "—".
        total_si = sum(
            int((doc.get("run_data", {}) or {}).get("solver_iterations", 0) or 0)
            for doc in raw.get("documents", []) or []
        )
        run["contradictions"] = total_si if total_si > 0 else None

    exp3_runs.sort(key=lambda item: ["ILP", "ILP + Confidence", "Confidence Merge", "Unknown"].index(item.get("strategyLabel", "Unknown")) if item.get("strategyLabel", "Unknown") in ["ILP", "ILP + Confidence", "Confidence Merge", "Unknown"] else 99)

    for run in exp4_runs:
        run_id = (run.get("id") or "").lower()
        source = (run.get("sourcePath") or "").lower()
        if "deepseek" in run_id or "deepseek" in source:
            run["model"] = "DeepSeek V3.2"
        elif "gpt" in run_id or "gpt" in source:
            run["model"] = "GPT OSS 120B"

        if "post" in run_id or "closure" in run_id:
            run["variant"] = "post-hoc"
        else:
            run["variant"] = "raw"

        if "matres" in run_id or "matres" in source:
            run["dataset"] = "MATRES"
        else:
            run["dataset"] = "TimebankNT"

    exp4_runs.sort(key=lambda item: ((item.get("model") or ""), item.get("dataset") or "", item.get("variant") != "raw"))

    exp1a_data = _build_exp1a_data()

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "exp2": [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(exp2_files)],
            "exp3": [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(exp3_files)],
            "exp4": [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(exp4_files)],
            "exp5": [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(exp5_files)],
            "exp6": [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(exp6_files)],
            "exp7": [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(exp7_files)],
        },
        "exp1aData": exp1a_data,
        "exp2Runs": exp2_runs,
        "exp2Data": exp2_data,
        "exp3Runs": exp3_runs,
        "exp4Runs": exp4_runs,
        "exp56Data": exp56_data,
        "exp7Data": exp7_data,
    }
    return payload


def main() -> None:
    # Clean old detail files
    if DETAIL_DIR.exists():
        import shutil
        shutil.rmtree(DETAIL_DIR)

    payload = build_payload()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_FILE.relative_to(ROOT)}")

    detail_count = len(list(DETAIL_DIR.glob("*.json"))) if DETAIL_DIR.exists() else 0
    print(f"Wrote {detail_count} detail files to {DETAIL_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
