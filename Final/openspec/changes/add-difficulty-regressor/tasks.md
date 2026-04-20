# Tasks: Add Difficulty Regressor

## 0. Data Construction (Prerequisite)
Create a unified dataset combining NarrativeTime annotations with Timebank Dense metadata.

**Strategy (Revised):**
1. Run `nt2tml.py` to generate TimeML files from NT JSONL (includes event_refs with eid/eiid)
2. Parse generated TimeML files using `parser.from_timeml_file()` to create base Document objects
3. Parse `timebanck_corrected/*.tml` files to build metadata lookup by (doc_name, eid)
4. Enrich Event objects with MAKEINSTANCE metadata (propagate to Event, not just EventInstance)

- [x] 0.1 Create `data/construct_combined_dataset.py` script (initial version - needs refactoring)
- [x] 0.2 Run `nt2tml.py` to generate TimeML files from NT JSONL to output directory
- [x] 0.3 Refactor script with two-phase approach:
  - [x] 0.3.1 Create Documents from generated NT TimeML files using `Document(html_path=path)`
  - [x] 0.3.2 Build metadata lookup from `timebanck_corrected/*.tml`:
    - Key: (doc_name, eid) -> {class_} from EVENT tags
    - Key: (doc_name, eid) -> {tense, aspect, polarity, pos, modality} from MAKEINSTANCE (via eventID)
    - Key: (doc_name, tid) -> {type, value, temporalFunction, functionInDocument} from TIMEX3
  - [x] 0.3.3 For each Document, update Event.class_, Event.tense, Event.aspect, Event.pos, etc. from lookup
  - [x] 0.3.4 For each Document, update Timex.timex_type, Timex.value from lookup
  - [x] 0.3.5 Collect Signals from Timebank and add to Document
- [x] 0.4 Save combined dataset as `data/TimebankNT/timebankNT_combined.pkl`
- [x] 0.5 Verify metadata coverage shows significant improvement (target: >90% for class_, tense, timex_type)

## 1. Metadata Analysis (Data Exploration)
- [x] 1.1 Load `timebankNT_start_point_docs_cleaned_2.pkl` dataset
- [x] 1.2 Analyze entity metadata:
  - [x] 1.2.1 Print available fields for sample Event objects (id, text, offsets, class_, tense, pos, nt_type, instances)
  - [x] 1.2.2 Print available fields for sample Timex objects (id, text, offsets, timex_type, value, is_dct)
  - [x] 1.2.3 Print available fields for EventInstance objects (eiid, tense, aspect, polarity, pos, modality)
  - [x] 1.2.4 Examine Document metadata (signals, isolated_entities, nt_annotations)
- [x] 1.3 Catalog unique values for categorical fields (class_, tense, aspect, timex_type, nt_type)
- [x] 1.4 Document findings for feature extraction design

**Findings from Task 1 (Original Dataset - Sparse Metadata):**
- 96.9% of entities have None metadata (sparse)
- Only 53/1712 events have populated class_, tense, pos
- timex_type is not populated (None for all 289 timexes)
- Need to run Task 0 to enrich documents with Timebank metadata

**Findings from Task 1 (Combined Dataset - After Task 0):**
- Metadata coverage dramatically improved after combining with Timebank:
  - Event class_: 99.9% coverage (1713/1715 events)
  - Event tense: 99.9% coverage
  - Timex type: 95.5% coverage (276/289 timexes)
- Event class distribution: OCCURRENCE (931), REPORTING (226), I_ACTION (226), I_STATE (126), STATE (120), ASPECTUAL (68), PERCEPTION (16)
- Tense distribution: PAST (536), NONE (408), PRESENT (390), INFINITIVE (175), PRESPART (103), FUTURE (60), PASTPART (41)
- Timex type distribution: DATE (202), DURATION (42), TIME (30), SET (2)
- Total: 36 documents, 1715 events, 289 timexes

## 2. Feature Extraction Module
- [x] 2.1 Create `src/tre/difficulty/__init__.py` package
- [x] 2.2 Implement `src/tre/difficulty/feature_extraction.py`:
  - [x] 2.2.1 Token distance calculation between entity pairs
  - [x] 2.2.2 Sentence distance calculation
  - [x] 2.2.3 Pair typology features (Event-Event, Event-Timex, Timex-Timex)
  - [x] 2.2.4 Event metadata features (tense, aspect, class_, pos, polarity, modality, nt_type)
  - [x] 2.2.5 Timex metadata features (timex_type, value pattern, is_dct)
  - [x] 2.2.6 Contextual features (same sentence check, signal word detection)
  - [x] 2.2.7 `extract_pair_features(entity_a, entity_b, document)` main function
  - [x] 2.2.8 Combined features (same_tense, same_class, same_aspect, same_polarity, same_pos, same_timex_type, involves_dct, both_have_values, tense_shift)

**Implementation Notes (Task 2):**
- Created `PairFeatures` dataclass with 50+ features organized into categories:
  - **Distance**: token_distance, sentence_distance, char_distance
  - **Typology**: pair_type (EVENT_EVENT, EVENT_TIMEX, TIMEX_TIMEX)
  - **Entity metadata**: class_, tense, aspect, polarity, pos, modality, nt_type for events; timex_type, is_dct, value_pattern for timexes
  - **Contextual**: same_sentence, has_signal_between, signal_count
  - **Combined**: same_tense, same_class, same_aspect, same_polarity, same_pos, same_timex_type, involves_dct, both_have_values, tense_shift
- `to_feature_vector()` method generates 107 numeric features with one-hot encoding for categorical values
- Added `extract_all_pair_features()` convenience function for bulk extraction
- Signal detection uses both document Signal objects and common temporal signal word list (26 words)
- Tense shift feature captures specific tense transitions (e.g., PAST_PRESENT, PRESENT_FUTURE)

## 3. Difficulty Scoring Module

**Prerequisites completed:**
- [x] 3.0.1 Add MiniMax M2.5 to `config/models_settings.json`
- [x] 3.0.2 Update ensemble models in design.md: DeepSeek V3.2, GPT OSS 120B, MiniMax M2.5
- [x] 3.0.3 Add `split_dataset()` to `src/tre/utils/data_utils.py` (val/big_test/small_test/excluded)
- [x] 3.0.4 Update `experiments/run_experiments.ipynb` to use `split_dataset()`
- [x] 3.0.5 Add data loading guidance to `CLAUDE.md`

**Difficulty metric:** accuracy-based: `difficulty = 1 - (correct_count / 6)` where 6 = 3 models x 2 runs.

**Data:** Val set (10 docs, ~48K TLinks) from `split_dataset()`.

**Implementation:**
- [x] 3.1 Implement `src/tre/difficulty/difficulty_scorer.py`:
  - [x] 3.1.1 `DifficultyScorer` class with `models` list and `n_runs` parameter
  - [x] 3.1.2 `estimate_cost(docs, batch_size)` method — runs 1 doc with 1 model to measure time/tokens, then extrapolates total cost for full ensemble
  - [x] 3.1.3 `run_single(docs, model, run_id, batch_size, save_dir)` method — runs one pairs classification pass, saves result incrementally
  - [x] 3.1.4 `run_ensemble(docs, batch_size, save_dir)` method — loops over models x runs, calls `run_single`, skips already-saved runs
  - [x] 3.1.5 `compute_difficulty_scores(save_dir)` method — loads all saved run results, compares predicted vs gold per pair, computes `1 - (correct/total_runs)`
  - [x] 3.1.6 Save final difficulty scores to `results/difficulty_scores/` as pickle + JSON
- [x] 3.2 Add notebook section for difficulty scoring:
  - [x] 3.2.1 Cost estimation cell (runs `estimate_cost` on 1 val doc)
  - [x] 3.2.2 Full ensemble run cell (runs `run_ensemble` on all val docs)
  - [x] 3.2.3 Difficulty computation cell (runs `compute_difficulty_scores`)

## 4. Correlation Analysis & Feature Selection
- [x] 4.1 Create analysis utilities in `src/tre/difficulty/analysis.py`:
  - [x] 4.1.1 Compute correlation between each feature and difficulty score
  - [x] 4.1.2 Perform statistical significance testing for each feature
  - [x] 4.1.3 Identify strongest correlating features (e.g., "Distance > 2 sentences", "Event Class: State")
  - [x] 4.1.4 Apply feature selection method (e.g., mutual information, permutation importance, or recursive feature elimination)
  - [x] 4.1.5 Select only statistically significant features for final regressor
  - [x] 4.1.6 Generate correlation report/visualization

## 5. Difficulty Regressor Module
- [x] 5.1 Implement `src/tre/difficulty/difficulty_regressor.py`:
  - [x] 5.1.1 Create `DifficultyRegressor` class wrapping scikit-learn (GradientBoostingRegressor)
  - [x] 5.1.2 Implement `fit(features, difficulty_scores, selected_features=None)` method
  - [x] 5.1.3 Implement `predict(features)` method
  - [x] 5.1.4 Add `save_model()` and `load_model()` persistence
  - [x] 5.1.5 Implement `get_pair_difficulty(entity_a, entity_b, context)` convenience function
  - [x] 5.1.6 Store selected feature names in model for consistent inference
  - [x] 5.1.7 Implement `evaluate()` with MSE, MAE, R², Spearman, bucket confusion matrix
  - [x] 5.1.8 Add `print_evaluation()` helper for formatted output
  - [x] 5.1.9 Add notebook cell for baseline structural regressor (Section 11)
- [x] 5.2 Implement `src/tre/difficulty/embedding_model.py` — combined model:
  - [x] 5.2.1 `EntityEmbedder` class: sentence-transformer embeddings with context extraction and caching
  - [x] 5.2.2 `DifficultyDataset` PyTorch Dataset for paired data (emb_a, emb_b, struct, difficulty)
  - [x] 5.2.3 `CombinedDifficultyModel` two-branch architecture (struct branch + embedding towers with interaction)
  - [x] 5.2.4 `train_combined_model()` end-to-end training with auxiliary losses and early stopping
  - [x] 5.2.5 `load_combined_model()` and `predict_pair_difficulty()` inference helpers
  - [x] 5.2.6 Add torch and sentence-transformers to pyproject.toml
  - [x] 5.2.7 Update `__init__.py` exports
  - [x] 5.2.8 Add notebook cell for combined model training (Section 12)

## 6. Experiment Integration
- [ ] 6.1 Add `run_difficulty_experiment()` function to `experiments/experiments_utils.py`:
  - [ ] 6.1.1 Load dataset via `load_dataset()` + `split_dataset()` (val set for training, test sets for evaluation)
  - [ ] 6.1.2 Run ensemble on val set via `DifficultyScorer.run_ensemble()`
  - [ ] 6.1.3 Compute difficulty scores via `DifficultyScorer.compute_difficulty_scores()`
  - [ ] 6.1.4 Extract features for all val set pairs
  - [ ] 6.1.5 Run correlation study and feature selection (keep only significant features)
  - [ ] 6.1.6 Train DifficultyRegressor with selected features on val set
  - [ ] 6.1.7 Evaluate regressor on big_test and small_test sets
  - [ ] 6.1.8 Save results and model
- [ ] 6.2 Add difficulty experiment section to `experiments/run_experiments.ipynb`
