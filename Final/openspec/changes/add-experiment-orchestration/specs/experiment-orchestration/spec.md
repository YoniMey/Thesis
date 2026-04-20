## ADDED Requirements

### Requirement: Config-Selection Experiment Orchestration
The system SHALL provide orchestration functions that sweep over a single parameter axis, calling `run_tlinks_extraction()` per variant, and returning a `Dict[str, ExperimentResults]` keyed by variant name.

#### Scenario: Conflict resolution comparison (Exp 3)
- **WHEN** `run_conflict_resolution_comparison()` is called with val docs, model, and calibrator
- **THEN** the system runs `run_tlinks_extraction()` for each of `ilp`, `ilp_confidence`, and `confidence` conflict resolution modes with `batch_mode="random"`
- **AND** returns `Dict[str, ExperimentResults]` with one entry per mode

#### Scenario: Batch mode comparison (Exp 6)
- **WHEN** `run_batch_mode_comparison()` is called with val docs, model, best conflict resolver, and difficulty model artifacts
- **THEN** the system runs `run_tlinks_extraction()` for each of `proximity`, `difficulty`, `connectivity` batch modes with confidence OFF
- **AND** returns `Dict[str, ExperimentResults]` with one entry per batch mode

#### Scenario: Threshold sweep (Exp 7)
- **WHEN** `run_threshold_sweep()` is called with val docs, model, best batch mode, best conflict resolver, calibrator, and thresholds list
- **THEN** the system runs `run_tlinks_extraction()` for each threshold value
- **AND** returns `Dict[str, ExperimentResults]` with one entry per threshold

### Requirement: Oracle Difficulty Score Extraction
The system SHALL derive per-pair oracle difficulty scores from completed baseline predictions by reading the `calibrated_confidence_score` already stored on each TLink in DocumentResult.

#### Scenario: Extract oracle scores from baseline results
- **WHEN** `extract_oracle_difficulty_scores(experiment_results)` is called with Exp 4 results
- **THEN** for each predicted TLink, it computes `difficulty = 1.0` if incorrect, `difficulty = 1.0 - calibrated_confidence_score` if correct
- **AND** handles `None` calibrated confidence by defaulting difficulty to `0.5`
- **AND** returns `Dict[doc_name, Dict[(source_str, target_str), float]]`

#### Scenario: Oracle vs random batch ordering (Exp 5)
- **WHEN** `run_oracle_batch_ordering()` is called with test docs and Exp 4 results
- **THEN** it extracts oracle scores and runs `run_tlinks_extraction()` twice (oracle ordering and random ordering)
- **AND** returns `Dict[str, ExperimentResults]` with keys `"oracle"` and `"random"`

### Requirement: Ablation Study Orchestration
The system SHALL run named ablation variants, each degrading one component of the full pipeline configuration.

#### Scenario: Run all ablation variants (Exp 9)
- **WHEN** `run_ablation_study()` is called with test docs, full pipeline config, and optional Exp 8 results
- **THEN** it runs variants A (random batching), B (naive conflict), C (raw confidence), D (no threshold)
- **AND** reuses Exp 8 `ExperimentResults` for variant E (full pipeline) if provided, otherwise runs it
- **AND** returns `Dict[str, ExperimentResults]` with keys `"random_batching"`, `"naive_conflict"`, `"raw_confidence"`, `"no_threshold"`, `"full_pipeline"`

### Requirement: Document Difficulty Orchestration
The system SHALL orchestrate document difficulty scorer training and evaluation, wrapping `tre.analysis.document_difficulty` functions.

#### Scenario: Train document difficulty model (Exp 1b)
- **WHEN** `run_document_difficulty_training()` is called with val docs and baseline `ExperimentResults`
- **THEN** it computes Z-score difficulty from per-document F1-macro, extracts document features, runs Kendall's Tau correlation, trains regression model
- **AND** returns trained `DocumentDifficultyAnalyzer`, model info, and feature correlations

#### Scenario: Evaluate document difficulty model (Exp 10)
- **WHEN** `run_document_difficulty_evaluation()` is called with trained analyzer, test docs, baseline results (Exp 4), and pipeline results (Exp 8)
- **THEN** it computes actual difficulty from both result sets, predicts difficulty on test docs, and evaluates
- **AND** returns Pearson, Spearman, MAE, RMSE, and scatter data for both baseline and pipeline comparisons

### Requirement: Cross-Dataset Gold Label Comparison
The system SHALL compare gold labels across all 7 datasets using robust entity alignment that does not rely solely on entity IDs.

#### Scenario: Robust entity alignment
- **WHEN** entity pairs are matched across datasets
- **THEN** matching uses entity text and character offsets as primary signal
- **AND** falls back to text + surrounding context window when offsets differ
- **AND** does not rely on entity IDs which differ across datasets

#### Scenario: Cross-dataset comparison analysis (Exp 12)
- **WHEN** `run_cross_dataset_comparison()` is called
- **THEN** it loads all 7 dataset files, identifies overlapping documents, aligns entity pairs robustly
- **AND** computes agreement rates, UNKNOWN flow (directional), per-document disagreement, label confusion matrices
- **AND** returns structured results suitable for dashboard visualization

### Requirement: Combined Multi-Source Dataset Construction
The system SHALL construct a combined dataset from overlapping documents across start-point datasets, with union gold labels.

#### Scenario: Build combined dataset (§2.4)
- **WHEN** `construct_combined_multi_source_dataset()` is called
- **THEN** it identifies the ~35 mutual documents across `timebankNT_start_point.pkl`, `timebank_dense_start_point.pkl`, `timebank_corrected_start_point.pkl`, and `matres_timebank.pkl`
- **AND** for each entity pair, sets the gold label set as the union of all gold labels from all datasets
- **AND** a prediction counts as correct if it matches any gold label in the union set
- **AND** saves the result as `data/datasets/combined_multi_source.pkl`

### Requirement: End-to-End Experiment Test Harness
The system SHALL include a test suite that validates all orchestration helpers using toy documents with mocked LLM predictions.

#### Scenario: Run test harness without LLM calls
- **WHEN** the test suite is executed
- **THEN** all orchestration helpers run successfully with synthetic data
- **AND** no external API calls are made
- **AND** output `ExperimentResults` have correct structure and non-null metrics
- **AND** serialization round-trips succeed
