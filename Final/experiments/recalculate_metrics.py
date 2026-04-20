"""
Recompute metrics for saved experiment results without re-running the LLM.

Walks experiments/results/ recursively, finds every ExperimentResults pickle
(i.e. a .pkl that has a sibling .json of the same name), unpickles it,
re-runs compute_all() (which now uses the fixed accuracy logic for the
"excluded" variant), and rewrites ONLY the JSON sibling.

The pkl files are NOT modified.

Usage:
    .venv\\Scripts\\python experiments/recalculate_metrics.py
    .venv\\Scripts\\python experiments/recalculate_metrics.py --dry-run
    .venv\\Scripts\\python experiments/recalculate_metrics.py --root experiments/results/exp3_conflict_resolution
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Literal, cast

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tre.extraction.results import DocumentResult, ExperimentResults  # noqa: E402
from tre.utils.data_utils import LegacyUnpickler  # noqa: E402

DEFAULT_ROOT = PROJECT_ROOT / "experiments" / "results"

JsonMode = Literal["closure", "pairs", "start_point_closure", "start_point_pairs"]


def _load_pickle(path: Path):
    with open(path, "rb") as f:
        return LegacyUnpickler(f).load()


def _pick_mode(obj: ExperimentResults, pkl_path: Path) -> JsonMode:
    """
    Infer to_json mode from the saved filename and the start_point attribute.

    Filename conventions seen under experiments/results/:
      *_pairs.pkl            → pairs mode
      *_pairs_closure.pkl    → closure mode (closure applied after pairs)
      *_batch.pkl            → pairs mode (BatchTLinkPredictor output)
      *_closure.pkl          → closure mode
      anything else          → closure (safe default)
    """
    start_point = bool(getattr(obj, "start_point", False))
    stem = pkl_path.stem.lower()

    if stem.endswith("_closure") or stem.endswith("_pairs_closure"):
        base: Literal["closure", "pairs"] = "closure"
    elif stem.endswith("_pairs") or stem.endswith("_batch"):
        base = "pairs"
    else:
        base = "closure"

    if start_point:
        return cast(JsonMode, f"start_point_{base}")
    return cast(JsonMode, base)


def _find_experiment_pkls(root: Path) -> list[Path]:
    """Return all .pkl files that have a sibling .json of the same stem."""
    out: list[Path] = []
    for pkl in root.rglob("*.pkl"):
        if pkl.with_suffix(".json").exists():
            out.append(pkl)
    return sorted(out)


# Attributes added to DocumentResult after some pkl files were saved.
# Patched on old objects before recomputing so _compute_metrics() succeeds
# and to_json() doesn't crash on missing fields.
_DOC_RESULT_DEFAULTS: dict[str, object] = {
    "solver_iterations": 0,
    "direct_predictions": [],
    "inferred_tlinks": [],
    "corrected_tlinks": [],
    "top_k_confusion_matrix": {},
    "num_iterations": 0,
    "num_contradictions": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "unique_responses": [],
    "pair_response_map": {},
    "z_score": 0.0,
    "view_data": {},
}


def _recalc(pkl_path: Path, dry_run: bool) -> tuple[bool, str]:
    obj = _load_pickle(pkl_path)
    if not isinstance(obj, ExperimentResults):
        return False, f"skip (not ExperimentResults: {type(obj).__name__})"

    # Only recompute metrics (the accuracy fix lives in _compute_metrics).
    # Skipping compute_all() avoids re-running expensive closure/view/correlation
    # steps and sidesteps backward-compat issues on old pkl objects.
    for doc_res in obj.doc_results.values():
        if isinstance(doc_res, DocumentResult):
            for attr, default in _DOC_RESULT_DEFAULTS.items():
                if not hasattr(doc_res, attr):
                    setattr(doc_res, attr, default)
            doc_res._compute_metrics()  # repopulates y_gold, y_pred, metrics_variants

    obj._compute_metrics()  # aggregates from doc_results.y_gold/y_pred

    incl = obj.metrics_variants.get("included", {})
    excl = obj.metrics_variants.get("excluded", {})
    summary = (
        f"acc(incl)={incl.get('accuracy', 0):.4f} "
        f"acc(excl)={excl.get('accuracy', 0):.4f} "
        f"f1M(excl)={excl.get('f1_macro', 0):.4f}"
    )

    if dry_run:
        return True, f"[dry] {summary}"

    # Point save_dir_path at the pkl's own directory so to_json writes the
    # JSON next to the pkl regardless of what path was pickled.
    obj.save_dir_path = str(pkl_path.parent)
    mode = _pick_mode(obj, pkl_path)
    obj.to_json(save=True, mode=mode)
    return True, f"{summary} [mode={mode}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"Directory to scan (default: {DEFAULT_ROOT})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Recompute metrics but do not overwrite any JSON.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.exists():
        print(f"[error] root does not exist: {root}")
        sys.exit(1)

    pkl_files = _find_experiment_pkls(root)
    print(f"Scanning: {root}")
    print(f"Found {len(pkl_files)} ExperimentResults pkl(s) (pkl + sibling json).\n")

    total = ok = skipped = failed = 0
    for pkl in pkl_files:
        total += 1
        rel = pkl.relative_to(root)
        try:
            success, summary = _recalc(pkl, args.dry_run)
            if success:
                ok += 1
                print(f"  OK  {rel}  {summary}")
            else:
                skipped += 1
                print(f"  --  {rel}  {summary}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  XX  {rel}  ERROR: {e}")
            traceback.print_exc()

    print(
        f"\nDone. processed={total} ok={ok} skipped={skipped} failed={failed} "
        f"(dry_run={args.dry_run}, pkl NEVER modified)"
    )


if __name__ == "__main__":
    main()
