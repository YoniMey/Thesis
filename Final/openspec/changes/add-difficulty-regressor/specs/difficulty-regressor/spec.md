## ADDED Requirements

### Requirement: Feature Extraction for Entity Pairs
The system SHALL extract features from entity pairs that are available at inference time, including:
- Token distance between entities
- Sentence distance between entities
- Pair typology (Event-Event, Event-Timex, Timex-Timex)
- Event metadata (class_, tense, aspect, pos, polarity, modality, nt_type)
- Timex metadata (timex_type, value pattern, is_dct)
- Contextual features (same sentence, nearby signal words)

#### Scenario: Extract features from Event-Event pair
- **WHEN** given two Event entities and a Document context
- **THEN** return a dictionary with all applicable features including pair type "Event-Event"

#### Scenario: Extract features from Event-Timex pair
- **WHEN** given an Event and a Timex entity with a Document context
- **THEN** return a dictionary with features from both entity types and pair type "Event-Timex"

#### Scenario: Handle missing metadata gracefully
- **WHEN** an entity has None/missing metadata fields
- **THEN** use default values or "UNKNOWN" for missing categorical fields

### Requirement: Ensemble-Based Difficulty Scoring
The system SHALL compute difficulty scores using an ensemble of 3 models (DeepSeek V3.2, GPT OSS 120B, Qwen3 VL 235B) with 2 runs each, totaling 6 predictions per pair.

#### Scenario: Score pairs with ensemble
- **WHEN** given a list of entity pairs and documents
- **THEN** run predictions with all 3 models x 2 runs and compute mean difficulty per pair

#### Scenario: Compute difficulty metric
- **WHEN** predictions are collected for a pair
- **THEN** calculate difficulty as negative log-probability (loss) or margin, normalized to 0-1 range

#### Scenario: Handle prediction failures gracefully
- **WHEN** a model run fails for a pair
- **THEN** exclude that run from the mean calculation rather than failing entirely

### Requirement: Statistical Feature Selection
The system SHALL select only statistically significant features for the final regressor based on correlation analysis.

#### Scenario: Compute feature correlations
- **WHEN** given feature matrix and difficulty scores
- **THEN** compute Pearson/Spearman correlation and p-values for each feature

#### Scenario: Select significant features
- **WHEN** applying feature selection with a p-value threshold (default 0.05)
- **THEN** return only features that pass the significance test

#### Scenario: Generate correlation report
- **WHEN** correlation analysis is complete
- **THEN** produce a report showing feature importance rankings and significance levels

### Requirement: Difficulty Regressor Training and Inference
The system SHALL train a scikit-learn regressor to predict difficulty from selected features and provide inference capabilities.

#### Scenario: Train regressor on labeled data
- **WHEN** given feature matrix and difficulty scores with selected features
- **THEN** train a RandomForestRegressor or GradientBoostingRegressor model

#### Scenario: Save and load regressor model
- **WHEN** regressor is trained
- **THEN** save model to pickle file including selected feature names for consistent inference

#### Scenario: Predict difficulty for new pairs
- **WHEN** `get_pair_difficulty(entity_a, entity_b, document)` is called
- **THEN** extract features, apply feature selection, and return normalized difficulty score (0-1)

### Requirement: Difficulty Experiment Runner
The system SHALL provide a `run_difficulty_experiment()` function in experiments_utils.py following the pattern of existing experiment runners.

#### Scenario: Run complete difficulty experiment
- **WHEN** `run_difficulty_experiment(docs, models, n_runs)` is called
- **THEN** execute metadata audit, ensemble scoring, feature extraction, correlation analysis, feature selection, and regressor training

#### Scenario: Save experiment results
- **WHEN** experiment completes
- **THEN** save results to pickle and JSON files in the configured results directory

### Requirement: Difficulty-Aware Batch Ordering
The system SHALL support a "difficulty" batch mode in TlinkClosure that prioritizes easier pairs for classification first.

#### Scenario: Get batch sorted by difficulty
- **WHEN** `get_next_batch(mode="difficulty", difficulty_regressor=regressor)` is called
- **THEN** return pairs sorted by ascending predicted difficulty (easy first)

#### Scenario: Fallback without regressor
- **WHEN** difficulty mode is requested but no regressor is provided
- **THEN** fall back to default connectivity-based ordering with a warning
