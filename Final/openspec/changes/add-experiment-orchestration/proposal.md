# Change: Add Experiment Orchestration Helpers and Test Harness

## Why

The final experiments plan (12 experiments) requires running multiple experiment configurations with different parameter combinations. The core pipeline functions (`run_tlinks_extraction`, `run_pairs_classification`) already accept all needed parameters, but there are no orchestration wrappers that loop over parameter axes and produce structured `ExperimentResults` outputs. Each experiment currently requires manual notebook cells to configure and loop over variants. Additionally, there is no end-to-end test harness to verify the full experiment pipeline with toy data before committing to expensive LLM runs.

All orchestration helpers return `ExperimentResults` objects. Metrics comparison and analysis is handled downstream by the dashboard (separate change: `update-dashboard-experiments`).

## What Changes

### 1. Orchestration Helpers (`experiments/experiments_utils.py`)

New functions wrapping existing pipelines with parameter-sweep logic. All return `ExperimentResults` objects (one per variant):

- **`run_conflict_resolution_comparison()`** (Exp 3) — sweep conflict resolution modes with fixed `random` batch mode on val docs
- **`run_batch_mode_comparison()`** (Exp 6) — sweep batch modes with best conflict resolver on val docs
- **`run_threshold_sweep()`** (Exp 7) — sweep confidence thresholds with best batch mode + conflict resolver on val docs
- **`run_ablation_study()`** (Exp 9) — run named ablation variants, each degrading one component from Exp 8 best config
- **`run_document_difficulty_training()`** (Exp 1b) — orchestrate document difficulty scorer training from baseline results
- **`run_document_difficulty_evaluation()`** (Exp 10) — evaluate trained model against actual difficulty from Exp 4/Exp 8 results
- **`extract_oracle_difficulty_scores()`** (Exp 5 helper) — derive per-pair oracle difficulty from baseline predictions (reads `calibrated_confidence_score` already stored on TLinks in DocumentResult)
- **`run_oracle_batch_ordering()`** (Exp 5) — compare oracle vs random batch ordering on test docs
- **`run_cross_dataset_comparison()`** (Exp 12) — gold label agreement analysis across all 7 datasets with robust entity alignment
- **`construct_combined_multi_source_dataset()`** (§2.4) — build the Combined Multi-Source dataset from overlapping documents

### 2. End-to-End Experiment Test Harness

A test suite using toy documents (small synthetic TimeML docs with known gold labels) that exercises the full experiment pipeline without LLM calls (mocked predictions).

## Impact

- Affected code:
  - `experiments/experiments_utils.py` — new orchestration functions
  - `tre/analysis/document_difficulty.py` — already exists, orchestration wrappers call into it
  - `tre/difficulty/document_features.py` — already exists, used by Exp 1b/10 orchestration
  - `data/construct_datasets.py` — extend with combined multi-source dataset construction
  - New test files under `tests/`
- No breaking changes to existing function signatures (all new functions)
- Affected specs: experiment-orchestration (new capability)
