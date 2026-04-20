# Future Changes — Implementation Gaps for Final Experiments

## ~~1. Add `random` batch mode to `get_next_batch()`~~ — DONE

Implemented in change `add-random-batch-mode`. Added `"random"` mode with seeded RNG (`seed` parameter) to `get_next_batch()`, and propagated the Literal type through `IterativeTLinkExtractor`, `get_predictor()`, and `run_tlinks_extraction()`.

---

## ~~2. Fix `run_pairs_classification` for Experiment 5~~ — DONE

**Where**: `experiments/experiments_utils.py` — `run_pairs_classification()`

**Gap**: The function has an explicit `TODO` on line 220: *"needs to be modifyed (follow the run_tlinks_extraction)"*. Several issues prevent it from supporting the plan's Experiment 5 (Baseline Pairs):

1. **`start_point` not passed to `DocumentResult`**: `DocumentResult(...)` is constructed without `start_point=start_point`, so metrics are computed with wrong relation set.
2. **No `apply_closure` support**: The plan's Exp 5b requires running pairs prediction and then applying post-hoc closure + conflict resolution (`apply_closure=True` in `BatchTLinkPredictor`). `run_pairs_classification` doesn't expose or pass this parameter. 

3. **No contradiction counting for Exp 5a**: The plan needs to count contradictions in raw pair predictions without resolving them. Currently there's no mechanism to construct a closure post-hoc just for contradiction detection, nor any way to report contradiction counts in the pairs pipeline.
4. **No `corrected_tlinks` / `inferred_tlinks` tracking**: When `apply_closure=True`, the function should track which TLinks were corrected vs. inferred (like `run_tlinks_extraction` does), and report F1 before vs. after resolution.

- **Need to think about where dose the contradiction counting, closure algorithem and conflicts resolution should be implemented because they should be calculated on an allready calculated full document predictions.**

**What to do**:
- Pass `start_point=start_point` to all `DocumentResult(...)` calls.
- Add `apply_closure: bool = False` parameter to `run_pairs_classification`.
- When `apply_closure=True`, after collecting all raw predictions for a document, construct a `TlinkClosure`, feed predictions, detect contradictions (store count), resolve via ILP, and store `corrected_tlinks` / `inferred_tlinks` on the `DocumentResult`.
- Add a contradiction-counting utility: build closure from raw predictions and count contradictions without resolving, for Exp 5a reporting.
- Align the function's structure with `run_tlinks_extraction` (guidelines loading, proper save modes, etc.).

---

## ~~3. Implement ILP + Confidence Weighting for Experiment 3~~ — DONE

Implemented. `TemporalILP.set_problem()` accepts `confidence_weights` dict, ILP objective uses them (defaults to 0.5). `TlinkClosure.solve_contradictions_ilp(use_confidence=True)` builds and passes confidence weights. Dispatcher routes `"ilp_confidence"` to this path.

---

## ~~4. Wire conflict resolution dispatch through callers and implement remaining strategies~~ — DONE

Implemented with a two-parameter design to separate concerns:
- `conflict_resolution: Literal["accumulate", "confidence"]` — controls TlinkClosure accumulation behavior during `update_tlinks()`
- `contradiction_solver: Literal["ilp", "ilp_confidence", "naive"]` — controls which solver `solve_contradictions()` dispatches to

*Changes made:*
- `IterativeTLinkExtractor` and `BatchTLinkPredictor`: added `contradiction_solver` parameter, `forward()` and `_apply_closure()` now call `solve_contradictions(method=self.contradiction_solver)` instead of `solve_contradictions_ilp()` directly.
- `get_predictor()`, `run_tlinks_extraction()`: propagate `contradiction_solver`.
- `run_pairs_classification()`: fixed duplicate `conflict_resolution` parameter bug — renamed the solver parameter to `contradiction_solver`.
- `TlinkClosure.solve_contradictions()`: dispatches `"ilp"`, `"ilp_confidence"`, and `"naive"` (returns `[]`).
- Naive mode: in `forward()`, the solver loop is skipped entirely when `contradiction_solver="naive"`, relying on `reset_contradiction(mode="after")` fallback (first prediction wins).
- Contradiction metrics cleanup: renamed `overall_contradiction_counter` to `overall_solver_iterations` (counts ILP invocations). Added final closure recomputation after all batches to count actual contradiction pairs (`num_contradiction_pairs`). `DocumentResult` now has separate `num_contradictions` (pair count) and `solver_iterations` fields, both serialized in `to_json()`.
- `"confidence"` mode is handled at TlinkClosure init level (inline resolution during `update_tlinks`), not as a solver strategy.

---

## 5. Add experiment orchestration helpers for new experiments

**Where**: `experiments/experiments_utils.py` (new functions) or notebook cells

**Gap**: The existing utility functions (`run_tlinks_extraction`, `run_pairs_classification`, `run_isotonic_calibration`, `run_isolation_experiment`) cover the core pipelines but don't provide orchestration for the specific experiments in the plan. Running experiments requires manually configuring and looping over parameter combinations in the notebook.

**Existing code support**:
- `run_tlinks_extraction()` already accepts all needed parameters: `batch_mode`, `contradiction_solver`, `conflict_resolution`, `confidence_threshold`, `difficulty_scores`, `difficulty_model`, `confidence_calibrator`.
- `run_pairs_classification()` already supports `solve_contradictions`, `contradiction_solver`, `conflict_resolution`.
- `tre.analysis.document_difficulty` provides `DocumentDifficultyAnalyzer` with `compute_difficulty_from_results()`, `extract_features()`, `run_correlation_analysis()`, `train_regression_model()`, `predict_difficulty()`, `evaluate()`, plus convenience functions (`train_document_difficulty_model()`, `evaluate_document_difficulty_model()`).
- `tre.difficulty.document_features.DocumentFeatures` extracts all document-level features listed in the plan.
- `run_isolation_experiment()` partially covers Exp 11.

**What to do** — add helper functions for:

1. **`run_conflict_resolution_comparison()`** (Exp 3): Run closure pipeline across conflict resolution modes (`ilp`, `ilp_confidence`, `confidence`) with fixed batch mode (`random`). Collect and compare metrics side-by-side.

2. **`run_batch_mode_comparison()`** (Exp 6): Run closure pipeline across batch modes (`proximity`, `difficulty`, `connectivity`) with best conflict resolver from Exp 3. Collect and compare metrics.

3. **`run_threshold_sweep()`** (Exp 7): Run closure pipeline across confidence thresholds (`[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]`) with best batch mode + conflict resolver. Collect metrics per threshold.

4. **`run_ablation_study()`** (Exp 9): Run named ablation variants (random batching, naive conflict, raw confidence, no threshold, full pipeline), each degrading one component from the Exp 8 best config. Report per-variant metrics and component contribution deltas.

5. **`run_document_difficulty_training()`** (Exp 1b): Orchestrate document difficulty scorer training — load Exp 4 baseline results for val docs, compute Z-score difficulty, extract features via `DocumentFeatures`, run Kendall's Tau correlation, train regression model. Wraps `tre.analysis.document_difficulty.train_document_difficulty_model()`.

6. **`run_document_difficulty_evaluation()`** (Exp 10): Load trained model from Exp 1b, compute actual difficulty from Exp 4 (baseline) and Exp 8 (full pipeline) results, predict difficulty on test docs, compute Pearson/Spearman/MAE/RMSE. Wraps `tre.analysis.document_difficulty.evaluate_document_difficulty_model()`.

7. **`run_cross_dataset_comparison()`** (Exp 12): Load all 7 dataset files, identify overlapping documents, align entity pairs by ID, compute per-pair and per-document gold label agreement rates, UNKNOWN flow analysis, and disagreement patterns. This is a new analysis function — no existing code covers it. **See section 8 below for full details.**

**Note**: Exp 5 (Oracle Batch Ordering) orchestration is covered by point 6 below (`extract_oracle_difficulty_scores` + `run_oracle_batch_ordering`). Exp 11 (Isolation & UNKNOWN Analysis) is partially covered by existing `run_isolation_experiment()` — may need extension for UNKNOWN distribution and correlation with difficulty.

Each helper should:
- Accept the shared experiment parameters (docs, model, batch_size, calibrator, etc.).
- Loop over the relevant axis of variation.
- Return a summary dict or DataFrame comparing all variants.
- Save individual `ExperimentResults` per variant with descriptive `name_tag`s.

---

## 6. Implement oracle difficulty score extraction for Experiment 5

**Where**: `experiments/experiments_utils.py` (new function)

**Gap**: Experiment 5 (Oracle Batch Ordering) requires extracting per-pair difficulty scores from a completed Experiment 6 (Pairs Prediction) run. There is no utility to take an `ExperimentResults` from pairs prediction and produce the `Dict[doc_name, Dict[(source, target), float]]` format that `run_tlinks_extraction` accepts via its `difficulty_scores` parameter.

**What to do**:
- Add a function `extract_oracle_difficulty_scores(experiment_results, confidence_calibrator)` that:
  1. Iterates over each `DocumentResult` in the experiment results.
  2. For each predicted TLink, compares against the gold label to determine correctness.
  3. Applies the calibrator to the raw confidence to get calibrated confidence.
  4. Computes difficulty: `1.0` if incorrect, `1.0 - calibrated_confidence` if correct.
  5. Returns `Dict[doc_name, Dict[(source_str, target_str), float]]`.
- The function should handle cases where confidence is `None` (default to difficulty `0.5` or similar).
- Add a helper `run_oracle_batch_ordering()` that orchestrates the full Exp 5 flow: load Exp 6 results → extract oracle scores → run closure with oracle ordering and random ordering → compare.

---

## 7. Dashboard modifications and testing

Review, modify, and test the dashboard based on the current implementation. Details TBD.

---

## 8. Cross-Dataset Comparison and Combined Dataset (Exp 12 + §2.4) — NOT COMPLETED

From openspec `add-experiment-orchestration` task 5. Depends on fixing `align_tlinks_across_documents()` — the current canonical matching in `tre/utils/data_utils.py` uses `(normalized_text, rank)` keys which is not robust enough for cross-dataset entity alignment.

### 8.1 Robust entity alignment across datasets
- Entity matching should use multiple signals (not just IDs, which differ across datasets):
  - Primary: entity text + character offsets
  - Fallback: text + surrounding context window (for offset misalignment)
  - Pair alignment: match `(source_text, source_offsets, target_text, target_offsets)` tuples
- Returns alignment mapping: `Dict[(dataset_a_pair_key), (dataset_b_pair_key)]`

### 8.2 Implement `run_cross_dataset_comparison()` (Exp 12)
- Loads all 7 dataset pickle files (4 start-point + 3 full-interval) via `load_dataset()`
- Groups into start-point and full-interval sets
- Identifies overlapping documents across datasets (by document name)
- Uses robust entity alignment (8.1) to match pairs within each shared document
- Computes per-pair gold label agreement across datasets
- Computes UNKNOWN flow: for each dataset pair, counts pairs UNKNOWN in one but definite in the other (directional)
- Computes per-document disagreement rates
- Returns structured results: agreement matrix, UNKNOWN flow table, per-document disagreement data, label confusion matrices per dataset pair, summary statistics

### 8.3 Implement `construct_combined_multi_source_dataset()` (§2.4)
- Uses entity alignment from 8.1 to match pairs across datasets
- Documents: the ~35 mutual documents across `timebankNT_start_point.pkl`, `timebank_dense_start_point.pkl`, `timebank_corrected_start_point.pkl`, and `matres_timebank.pkl`
- Gold labels: for each entity pair, the gold label set is the **union** of all gold labels from all datasets
- A prediction is correct if it matches **any** gold label in the union set
- Saves as `data/datasets/combined_multi_source.pkl`
- Extend `data/construct_datasets.py` to include this construction step
