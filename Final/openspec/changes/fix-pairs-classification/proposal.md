# Change: Fix run_pairs_classification for Experiment 5

## Why

`run_pairs_classification()` in `experiments/experiments_utils.py` has a TODO noting it needs to be modified to follow `run_tlinks_extraction`. Several bugs and missing features prevent it from supporting Experiment 5 (Baseline Pairs):

**Bugs:**
1. `start_point` not passed to `DocumentResult` (line 251) — metrics use wrong relation set (includes containment relations when it shouldn't).
2. `start_point` not passed to `ExperimentResults` (line 247) — same issue at experiment level.
3. `get_predictor()` passes `batch_mode` to `BatchTLinkPredictor` which doesn't accept it (line ~86) — latent TypeError.
4. `get_predictor()` doesn't forward `confidence_mode` and `confidence_calibrator` to `BatchTLinkPredictor` in pairs mode — confidence features silently ignored.
5. `create_batch_examples()` always loads `tlinks_guidelines.txt` regardless of `start_point` — wrong guidelines used for start-point experiments.

**Missing features:**
6. No post-hoc closure or contradiction detection on completed document predictions.
7. No dual-results output: when `solve_contradictions=True`, both pre-closure (raw pairs + contradiction count) and post-closure (after ILP resolution) experiment results should be saved.
8. No `corrected_tlinks` / `inferred_tlinks` tracking.

## What Changes

- **Bug fixes** (#1–#5): Fix parameter propagation in `run_pairs_classification` and `get_predictor`.
- **Contradiction detection** (#6): Always build `TlinkClosure` from all document predictions after batch processing completes. Count actual contradiction pairs via `closure.contradiction_pairs` (not `possible_contradiction_tlinks`, which tracks involved TLinks rather than contradiction pair count).
- **Dual results** (#7): When `solve_contradictions=True`, produce and save TWO `ExperimentResults`:
  1. **Pre-closure**: raw pair predictions + contradiction count + all metrics (same as `solve_contradictions=False`).
  2. **Post-closure**: predictions after contradiction resolution + corrected/inferred TLinks + all metrics.
- **Pluggable resolution method**: Add `conflict_resolution: Literal["ilp", "ilp_confidence", "confidence", "naive"] = "ilp"` parameter. Only `"ilp"` is implemented now; others raise `NotImplementedError` until Experiment 4 determines the best method.
- **TLink tracking** (#8): Populate `direct_predictions`, `corrected_tlinks`, `inferred_tlinks` on the post-closure `DocumentResult`.
- **Guidelines**: Load guidelines explicitly based on `start_point` instead of relying on `create_batch_examples`.

## Impact

- Affected code:
  - `experiments/experiments_utils.py` — `run_pairs_classification()` (primary)
  - `experiments/experiments_utils.py` — `get_predictor()` (bug fixes for pairs mode)
- No spec files exist yet; this change adds a new `pairs-classification` capability spec.
- No breaking changes to existing function signatures (all new parameters have defaults matching current behavior).
