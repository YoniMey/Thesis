"""
Recompute Exp 4 post-hoc contradiction correction using calibrated confidence.

What this script does:
1) Finds Exp4 raw pairs runs (`*_pairs.pkl`) under a root directory.
2) Loads each run as `ExperimentResults`.
3) For each document, calibrates direct prediction confidences.
4) Re-runs post-hoc contradiction correction from those calibrated raw predictions.
5) Saves a fresh closure `ExperimentResults` pickle + JSON.

Notes:
- It does NOT call the LLM again.
- It uses the saved raw pairs outputs from Exp4.
- By default it writes new outputs with a suffix to avoid overwriting existing closure results.
  Use `--overwrite` to regenerate the original `*_pairs_closure` artifacts.

Usage examples:
  .venv\\Scripts\\python scripts/recompute_exp4_posthoc_with_calibration.py
  .venv\\Scripts\\python scripts/recompute_exp4_posthoc_with_calibration.py --solver ilp_confidence --overwrite
  .venv\\Scripts\\python scripts/recompute_exp4_posthoc_with_calibration.py --calibrator-path calibrations/isotonic_calibrator_GPT OSS 120B_batch.pkl
"""

from __future__ import annotations

import argparse
import copy
import pickle
import sys
import traceback
from pathlib import Path
from typing import Any, Iterable, Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tre.calibration.isotonic import _to_probability, load_calibrator  # noqa: E402
from tre.domain.document import Document  # noqa: E402
from tre.domain.entities import TLink  # noqa: E402
from tre.domain.tlink_closure import TlinkClosure  # noqa: E402
from tre.extraction.results import DocumentResult, ExperimentResults  # noqa: E402
from tre.utils.data_utils import LegacyUnpickler  # noqa: E402

DEFAULT_ROOT = PROJECT_ROOT / "experiments" / "results" / "exp4_baseline_pairs"


def _load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return LegacyUnpickler(f).load()


def _save_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _iter_pairs_pickles(root: Path) -> list[Path]:
    all_pkls = sorted(root.rglob("*.pkl"))
    return [
        p
        for p in all_pkls
        if p.stem.endswith("_pairs")
        and not p.stem.endswith("_pairs_closure")
        and "doc_cache" not in {part.lower() for part in p.parts}
    ]


def _search_calibrator_candidates(model_name: str, mode: str) -> list[Path]:
    suffixes = ["_closure"] if mode == "closure" else ["_batch", ""]
    filenames = [f"isotonic_calibrator_{model_name}{suffix}.pkl" for suffix in suffixes]

    search_dirs = [
        PROJECT_ROOT / "experiments" / "calibrations",
        PROJECT_ROOT / "calibrations",
        PROJECT_ROOT / "calibrations" / "old",
        PROJECT_ROOT / "BaseLine",
    ]

    return [search_dir / filename for search_dir in search_dirs for filename in filenames]


def _load_calibrator_for_model(model_name: str, mode: str, explicit_path: Path | None) -> tuple[Any | None, str]:
    if explicit_path is not None:
        if not explicit_path.exists():
            return None, f"explicit calibrator not found: {explicit_path}"
        try:
            return load_calibrator(str(explicit_path)), str(explicit_path)
        except Exception as exc:  # noqa: BLE001
            return None, f"failed to load explicit calibrator {explicit_path}: {exc}"

    for candidate in _search_calibrator_candidates(model_name, mode):
        if not candidate.exists():
            continue
        try:
            return load_calibrator(str(candidate)), str(candidate)
        except Exception:
            continue

    return None, f"no calibrator found for model='{model_name}' mode='{mode}'"


def _as_tlink_list(value: Any) -> list[TLink]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [v for v in value.values() if isinstance(v, TLink)]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, TLink)]
    return []


def _calibrate_tlinks(tlinks: Iterable[TLink], calibrator: Any) -> int:
    updated = 0
    for tlink in tlinks:
        if not isinstance(tlink, TLink):
            continue
        raw_score = getattr(tlink, "confidence_score", None)
        prob = _to_probability(raw_score)
        if prob is None:
            continue
        try:
            calibrated = float(calibrator.predict([prob])[0])
        except Exception:
            continue
        tlink.calibrated_confidence_score = calibrated
        updated += 1
    return updated


def _get_closure_name_tag(pairs_name_tag: str | None, overwrite: bool) -> str | None:
    if pairs_name_tag is None:
        return "pairs_closure" if overwrite else "pairs_closure_recalibrated"
    if pairs_name_tag.endswith("_pairs"):
        return (
            pairs_name_tag[:-6] + "_pairs_closure"
            if overwrite
            else pairs_name_tag[:-6] + "_pairs_closure_recalibrated"
        )
    return (
        f"{pairs_name_tag}_pairs_closure"
        if overwrite
        else f"{pairs_name_tag}_pairs_closure_recalibrated"
    )


def _build_closure_result(
    pairs_result: ExperimentResults,
    contradiction_solver: Literal["ilp", "ilp_confidence", "naive"],
    conflict_resolution: Literal["accumulate", "confidence"],
    calibrator: Any,
    calibrator_path: str,
    overwrite: bool,
) -> ExperimentResults:
    closure_name_tag = _get_closure_name_tag(getattr(pairs_result, "name_tag", None), overwrite)

    closure_result = ExperimentResults(
        model=pairs_result.model,
        batch_size=pairs_result.batch_size,
        optimized_path=pairs_result.optimized_path,
        save_dir_path=pairs_result.save_dir_path,
        docs=pairs_result.docs,
        start_point=pairs_result.start_point,
        metrics_mode=getattr(pairs_result, "metrics_mode", "sklearn"),
        name_tag=closure_name_tag,
    )

    docs_by_name = {doc.name: doc for doc in pairs_result.docs if isinstance(doc, Document)}

    total_direct = 0
    total_calibrated = 0

    for doc_name, raw_doc_result in pairs_result.doc_results.items():
        doc = docs_by_name.get(doc_name)
        if doc is None:
            print(f"  [skip-doc] {doc_name}: document object not found in ExperimentResults.docs")
            continue

        direct_predictions = copy.deepcopy(_as_tlink_list(getattr(raw_doc_result, "direct_predictions", [])))
        total_direct += len(direct_predictions)
        total_calibrated += _calibrate_tlinks(direct_predictions, calibrator)

        closure = TlinkClosure(
            entities=doc.entities,
            start_point=pairs_result.start_point,
            conflict_resolution=conflict_resolution,
            confidence_calibrator=None,
        )
        closure.set_confidence_calibrator(calibrator)

        closure.reset_contradiction(mode="before")
        closure.update_tlinks(direct_predictions, mode="add", skip_contradiction=True)
        closure.reset_contradiction(mode="after")
        num_contradictions = len(getattr(closure, "contradiction_pairs", []))

        corrected_tlinks = closure.solve_contradictions(method=contradiction_solver)
        if corrected_tlinks:
            closure.reset_contradiction(mode="before")
            closure.update_tlinks(corrected_tlinks, mode="contradiction_correction", skip_contradiction=True)
            corrected_dict = {
                (tl.source.format_str(), tl.target.format_str()): tl
                for tl in corrected_tlinks
            }
            closure.reset_contradiction(mode="after", known_tlinks=corrected_dict)

        all_closure_tlinks = list(closure.all_tlinks.values())

        direct_predictions_dict = {
            (tlink.source.format_str(), tlink.target.format_str()): tlink
            for tlink in direct_predictions
        }
        corrected_tlinks_dict = {
            (tlink.source.format_str(), tlink.target.format_str()): tlink
            for tlink in corrected_tlinks
        }
        inferred_tlinks = {
            (tlink.source.format_str(), tlink.target.format_str()): tlink
            for tlink in all_closure_tlinks
            if (tlink.source.format_str(), tlink.target.format_str()) not in direct_predictions_dict
        }

        doc_result = DocumentResult(
            doc=doc,
            model=pairs_result.model,
            batch_size=pairs_result.batch_size,
            optimized_path=pairs_result.optimized_path,
            save_dir_path=pairs_result.save_dir_path,
            start_point=pairs_result.start_point,
            metrics_mode=getattr(raw_doc_result, "metrics_mode", "sklearn"),
        )
        doc_result.set_predicted_tlinks(all_closure_tlinks)
        doc_result.set_direct_predictions(direct_predictions_dict)
        doc_result.set_corrected_tlinks(corrected_tlinks_dict)
        doc_result.set_inferred_tlinks(inferred_tlinks)

        doc_result.set_running_time(getattr(raw_doc_result, "running_time", 0.0) or 0.0)
        doc_result.set_num_iterations(getattr(raw_doc_result, "num_iterations", 0) or 0)
        doc_result.set_num_contradictions(num_contradictions)
        doc_result.set_token_usage(
            getattr(raw_doc_result, "input_tokens", 0) or 0,
            getattr(raw_doc_result, "output_tokens", 0) or 0,
        )
        doc_result.set_solver_iterations(1 if corrected_tlinks else 0)

        doc_result.unique_responses = list(getattr(raw_doc_result, "unique_responses", []) or [])
        doc_result.pair_response_map = dict(getattr(raw_doc_result, "pair_response_map", {}) or {})
        doc_result.z_score = float(getattr(raw_doc_result, "z_score", 0.0) or 0.0)

        doc_result.compute_all()
        closure_result.add_doc_result(doc_result)

    closure_result.compute_all()

    print(
        f"  calibrated direct confidences: {total_calibrated}/{total_direct} "
        f"(calibrator={calibrator_path})"
    )

    return closure_result


def _save_outputs(
    closure_result: ExperimentResults,
    source_pairs_pkl: Path,
    overwrite: bool,
) -> tuple[Path, Path]:
    save_dir = source_pairs_pkl.parent

    if overwrite:
        # Keep canonical closure naming and overwrite if exists.
        pkl_out = Path(closure_result.save_dir_path) / f"{closure_result.id}.pkl"
        json_out = Path(closure_result.save_dir_path) / f"{closure_result.id}.json"
        closure_result.save_result_object()
        closure_result.to_json(save=True, mode="start_point_pairs" if closure_result.start_point else "pairs")
        return pkl_out, json_out

    # Save as side-by-side alternative run by temporarily overriding id.
    original_id = closure_result.id
    closure_result.id = f"{closure_result.id}_recalibrated"
    pkl_out = save_dir / f"{closure_result.id}.pkl"
    json_out = save_dir / f"{closure_result.id}.json"

    _save_pickle(pkl_out, closure_result)
    closure_result.to_json(save=True, mode="start_point_pairs" if closure_result.start_point else "pairs")
    closure_result.id = original_id

    return pkl_out, json_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"Exp4 root to scan (default: {DEFAULT_ROOT})",
    )
    parser.add_argument(
        "--solver",
        choices=["ilp", "ilp_confidence", "naive"],
        default="ilp_confidence",
        help="Contradiction solver for post-hoc correction (default: ilp_confidence)",
    )
    parser.add_argument(
        "--conflict-resolution",
        choices=["accumulate", "confidence"],
        default="accumulate",
        help="TLink merge strategy while rebuilding closure (default: accumulate)",
    )
    parser.add_argument(
        "--calibrator-mode",
        choices=["batch", "closure"],
        default="batch",
        help="Which calibrator variant to auto-load when --calibrator-path is omitted (default: batch)",
    )
    parser.add_argument(
        "--calibrator-path",
        type=Path,
        default=None,
        help="Optional explicit isotonic calibrator path to force for all runs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite canonical *_pairs_closure outputs instead of writing *_recalibrated variants.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run recomputation logic and print summaries without saving output files.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.exists():
        print(f"[error] root does not exist: {root}")
        sys.exit(1)

    pairs_pkls = _iter_pairs_pickles(root)
    print(f"Scanning: {root}")
    print(f"Found {len(pairs_pkls)} Exp4 raw pairs run(s).\n")

    total = 0
    ok = 0
    skipped = 0
    failed = 0

    for pkl_path in pairs_pkls:
        total += 1
        print(f"[run] {pkl_path.relative_to(root)}")

        try:
            loaded = _load_pickle(pkl_path)
            if not isinstance(loaded, ExperimentResults):
                skipped += 1
                print(f"  [skip] not ExperimentResults: {type(loaded).__name__}\n")
                continue

            calibrator, calib_info = _load_calibrator_for_model(
                model_name=loaded.model,
                mode=args.calibrator_mode,
                explicit_path=args.calibrator_path,
            )
            if calibrator is None:
                skipped += 1
                print(f"  [skip] {calib_info}\n")
                continue

            closure_result = _build_closure_result(
                pairs_result=loaded,
                contradiction_solver=args.solver,
                conflict_resolution=args.conflict_resolution,
                calibrator=calibrator,
                calibrator_path=calib_info,
                overwrite=args.overwrite,
            )

            included = closure_result.metrics_variants.get("included", {})
            excluded = closure_result.metrics_variants.get("excluded", {})
            print(
                "  metrics "
                f"acc(incl)={included.get('accuracy', 0.0):.4f} "
                f"acc(excl)={excluded.get('accuracy', 0.0):.4f} "
                f"f1M(excl)={excluded.get('f1_macro', 0.0):.4f}"
            )

            if args.dry_run:
                ok += 1
                print("  [dry-run] not saved\n")
                continue

            out_pkl, out_json = _save_outputs(
                closure_result=closure_result,
                source_pairs_pkl=pkl_path,
                overwrite=args.overwrite,
            )
            ok += 1
            print(f"  [saved] {out_pkl}")
            print(f"  [saved] {out_json}\n")

        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  [error] {exc}")
            traceback.print_exc()
            print()

    print(
        "Done. "
        f"processed={total} ok={ok} skipped={skipped} failed={failed} "
        f"(dry_run={args.dry_run}, overwrite={args.overwrite})"
    )


if __name__ == "__main__":
    main()
