# Tasks: Add Experiment Orchestration Helpers and Test Harness

## 1. Config-Selection Orchestration Helpers

- [x] 1.1 Implement `run_conflict_resolution_comparison()` (Exp 3)
  - Accepts: docs, model, batch_size, confidence_calibrator, shared params
  - Loops over `contradiction_solver` in `["ilp", "ilp_confidence"]` and `conflict_resolution="confidence"`
  - Fixed: `batch_mode="random"` to isolate conflict resolution effect
  - Calls `run_tlinks_extraction()` per variant
  - Returns `Dict[str, ExperimentResults]` keyed by variant name (e.g. `"ilp"`, `"ilp_confidence"`, `"confidence"`)
  - Saves each with `name_tag` like `"exp3_ilp"`, `"exp3_ilp_confidence"`, `"exp3_confidence"`

- [x] 1.2 Implement `run_batch_mode_comparison()` (Exp 6)
  - Accepts: docs, model, batch_size, contradiction_solver (best from Exp 3), `difficulty_scorer_factory`, shared params
  - Loops over `batch_mode` in `["proximity", "difficulty", "connectivity"]`
  - Confidence mode: OFF
  - Calls `run_tlinks_extraction()` per variant
  - Returns `Dict[str, ExperimentResults]` keyed by batch mode name
  - **Refactored**: replaced `difficulty_model/embedder/features` params with single `difficulty_scorer_factory`

- [x] 1.3 Implement `run_threshold_sweep()` (Exp 7)
  - Accepts: docs, model, batch_mode (best from Exp 6), contradiction_solver (best from Exp 3), confidence_calibrator, `difficulty_scorer_factory`, thresholds list (default `[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]`)
  - Loops over `confidence_threshold` values
  - Calls `run_tlinks_extraction()` per threshold
  - Returns `Dict[str, ExperimentResults]` keyed by threshold value
  - **Refactored**: replaced `difficulty_model/embedder/features` params with single `difficulty_scorer_factory`

## 2. DifficultyStrategy Refactor + Oracle Difficulty Helpers (Exp 5)

- [x] 2.0 Refactor: `DifficultyStrategy` class (`src/tre/difficulty/strategy.py`)
  - New unified per-document difficulty scorer replacing 4 separate params threaded through 3 layers
  - 3 modes: `oracle`, `model`, `precomputed`
  - `compute_scores(tlinks_closure)` returns `Dict[(i, j), float]` in TlinkClosure index space
  - `_entity_scores_to_index()` translates entity-object-keyed scores to index-based (bidirectional)
  - `_compute_model()` delegates to existing `precompute_difficulty_scores()`
  - Changes to existing code:
    - `TlinkClosure`: added `difficulty_scores` attribute, `set_difficulty_scorer(strategy)` method, removed `difficulty_scores` param from `get_next_batch()`
    - `IterativeTLinkExtractor`: replaced 4 params (`difficulty_scores`, `difficulty_model`, `difficulty_embedder`, `difficulty_features`) with `difficulty_scorer_factory` callable; factory called per-document in `forward()`
    - `get_predictor()`, `run_tlinks_extraction()`, `run_batch_mode_comparison()`, `run_threshold_sweep()`: all updated to use `difficulty_scorer_factory`
    - `smoke_test_difficulty.py`: updated to use new API

- [x] 2.1 Implement oracle difficulty scoring via `DifficultyStrategy(mode="oracle")`
  - `_compute_oracle()` iterates `DocumentResult.predicted_tlinks` vs `gold_tlinks`
  - Uses same entity normalization as `get_aligned_lists()` (unwrap EventInstance → Event)
  - Computes: `difficulty = 1.0` if incorrect, `difficulty = 1.0 - calibrated_confidence_score` if correct
  - Handles `None` calibrated confidence (default difficulty `0.5`)
  - Returns index-based `Dict[(i, j), float]` via `_entity_scores_to_index()`
  - No standalone `extract_oracle_difficulty_scores()` needed — logic lives in the strategy class

- [x] 2.2 Implement `run_oracle_batch_ordering()` (Exp 5) in `experiments/experiments_utils.py`
  - Builds oracle factory closure: `DifficultyStrategy(mode="oracle", doc_result=baseline_results.doc_results[doc_name])`
  - Runs `run_tlinks_extraction()` twice:
    - Oracle ordering: `batch_mode="difficulty"`, `difficulty_scorer_factory=oracle_factory`
    - Random ordering: `batch_mode="random"`, no factory
  - Both use same conflict resolution (best from Exp 3), confidence OFF (`confidence_threshold=0.0`)
  - Returns `Dict[str, ExperimentResults]` with keys `"oracle"` and `"random"`

## 3. Ablation Study Helper (Exp 9)

- [x] 3.1 Implement `run_ablation_study()` (Exp 9)
  - Accepts: docs, full pipeline config (best batch_mode, best contradiction_solver, best threshold, calibrator), Exp 8 results (optional, to reuse as variant E)
  - Defines ablation variants:
    - A: Random batching — `batch_mode="random"`, rest = best
    - B: Naive conflict — `contradiction_solver="naive"`, rest = best
    - C: Raw confidence — `confidence_calibrator=None`, rest = best
    - D: No threshold — `confidence_threshold=0.0`, rest = best
    - E: Full pipeline — all best (reuse Exp 8 `ExperimentResults` if provided)
  - Runs `run_tlinks_extraction()` per variant (skips E if reused)
  - Returns `Dict[str, ExperimentResults]` keyed by variant name

## 4. Document Difficulty Orchestration (Exp 1b + Exp 10)

- [x] 4.1 Implement `run_document_difficulty_training()` (Exp 1b)
  - Orchestration function in `experiments/experiments_utils.py`
  - Accepts: val docs, models list, n_pairs_runs, n_closure_runs, existing results, closure config, model_type, output_path
  - Checks which pairs/closure runs are missing per model, runs only what's needed
  - Difficulty computed via multi-run weighted Z-scores: `compute_document_difficulty_from_runs()` in `tre.difficulty.document.document_difficulty`
    - Per-run Z-scores normalized within each run across docs
    - Equal weight between pairs group (0.5) and closure group (0.5)
    - Per-run weight within group: 0.5 / n_runs_in_group
  - Extracts features, runs Kendall's Tau correlation, trains regression model
  - Saves trained analyzer, correlation report, and difficulty details JSON
  - Returns dict with analyzer, model_info, correlations, difficulty_scores, details, all results
  - Also added `compute_document_difficulty_from_runs()` wrapper that calls existing single-run `compute_document_difficulty_scores()` per run

- [x] 4.2 Implement `run_document_difficulty_evaluation()` (Exp 10)
  - Accepts: trained `DocumentDifficultyAnalyzer`, test docs (Dict), baseline_results (Exp 4), pipeline_results (Exp 8, optional)
  - Computes actual difficulty from Exp 4: `difficulty_baseline = -Z_score(f1_macro)`
  - Computes actual difficulty from Exp 8: `difficulty_pipeline = -Z_score(f1_macro)` (if provided)
  - Predicts difficulty on test docs using trained model
  - Evaluates via `evaluate_document_difficulty_model()` against both actual sets
  - Returns evaluation dict with Pearson, Spearman, MAE, RMSE, scatter data for both comparisons

## 5. Cross-Dataset Comparison and Combined Dataset (Exp 12 + §2.4)

- [ ] 5.1 Implement robust entity alignment across datasets
  - Entity matching uses multiple signals (not just IDs, which differ across datasets):
    - Primary: entity text + character offsets (Entity.__eq__ already compares text + offsets)
    - Fallback: text + surrounding context window (for offset misalignment)
    - Pair alignment: match `(source_text, source_offsets, target_text, target_offsets)` tuples
  - Returns alignment mapping: `Dict[(dataset_a_pair_key), (dataset_b_pair_key)]`

- [ ] 5.2 Implement `run_cross_dataset_comparison()`
  - Loads all 7 dataset pickle files (4 start-point + 3 full-interval) via `load_dataset()`
  - Groups into start-point and full-interval sets
  - Identifies overlapping documents across datasets (by document name)
  - Uses robust entity alignment (5.1) to match pairs within each shared document
  - Computes per-pair gold label agreement across datasets
  - Computes UNKNOWN flow: for each dataset pair, counts pairs UNKNOWN in one but definite in the other (directional)
  - Computes per-document disagreement rates
  - Returns structured results: agreement matrix, UNKNOWN flow table, per-document disagreement data, label confusion matrices per dataset pair, summary statistics (overall agreement rate, UNKNOWN ratio per dataset, most-disagreed documents)

- [ ] 5.3 Implement `construct_combined_multi_source_dataset()` (§2.4)
  - Uses entity alignment from 5.1 to match pairs across datasets
  - Documents: the ~35 mutual documents across `timebankNT_start_point.pkl`, `timebank_dense_start_point.pkl`, `timebank_corrected_start_point.pkl`, and `matres_timebank.pkl`
  - Gold labels: for each entity pair, the gold label set is the **union** of all gold labels from all datasets
  - A prediction is correct if it matches **any** gold label in the union set
  - Saves as `data/datasets/combined_multi_source.pkl`
  - Extend `data/construct_datasets.py` to include this construction step

## 6. End-to-End Test Harness

- [ ] 6.1 Create toy test fixtures
  - 3-5 small synthetic Documents with known gold TLinks (5-10 entities each)
  - Mock LLM predictions (deterministic, no API calls) with known correctness and confidence scores
  - Known expected metrics for validation

- [ ] 6.2 Test config-selection helpers (Exp 3, 6, 7)
  - Verify `run_conflict_resolution_comparison()` returns `ExperimentResults` for all 3 modes
  - Verify `run_batch_mode_comparison()` returns `ExperimentResults` for all 3 batch modes
  - Verify `run_threshold_sweep()` returns `ExperimentResults` for all threshold values
  - Check output structure: correct keys, non-null metrics, valid name_tags

- [ ] 6.3 Test DifficultyStrategy + oracle difficulty helpers (Exp 5)
  - Verify `DifficultyStrategy(mode="oracle")` produces correct index-based scores
  - Test with known predictions: correct + high calibrated_confidence -> low difficulty, incorrect -> difficulty 1.0
  - Test `None` calibrated_confidence handling (defaults to 0.5)
  - Verify `DifficultyStrategy(mode="precomputed")` translates entity-keyed scores correctly
  - Verify `run_oracle_batch_ordering()` produces two comparable `ExperimentResults`

- [ ] 6.4 Test ablation study helper (Exp 9)
  - Verify all 5 variants run and produce `ExperimentResults`
  - Verify Exp 8 result reuse works (variant E not re-run)

- [ ] 6.5 Test document difficulty helpers (Exp 1b, 10)
  - Verify `run_document_difficulty_training()` trains a model and returns correlations
  - Verify `run_document_difficulty_evaluation()` returns Pearson/Spearman/MAE/RMSE and scatter data for both baseline and pipeline comparisons

- [ ] 6.6 Test cross-dataset comparison and combined dataset (Exp 12, §2.4)
  - Verify robust entity alignment matches entities with same text+offsets but different IDs
  - Test agreement computation with known overlapping gold labels
  - Test UNKNOWN flow analysis (directional counts)
  - Handle edge cases: documents in only one dataset, entities with offset misalignment
  - Verify `construct_combined_multi_source_dataset()` produces valid dataset with union gold labels

- [ ] 6.7 Test ExperimentResults serialization round-trip
  - Save and reload each orchestration output
  - Verify metrics and metadata survive round-trip
