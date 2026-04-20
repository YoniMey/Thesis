# Design: Difficulty Regressor

## Context
The TRE system currently predicts temporal relations without quantifying prediction difficulty. Understanding which entity pairs are harder to classify enables:
- Better confidence calibration
- Targeted model improvement
- Failure mode analysis
- Active learning strategies
- **Batch ordering optimization:** Prioritizing easier pairs first in the iterative closure loop

## Data Prerequisite

### Problem: Sparse Metadata
The current `timebankNT_start_point_docs_cleaned_2.pkl` dataset has sparse entity metadata:
- 96.9% of events have `None` for class_, tense, pos
- All timexes have `None` for timex_type
- This limits feature extraction for difficulty prediction

### Solution: Data Construction Script
Create `data/construct_combined_dataset.py` to:
1. Load NT-based documents using existing `nt2tml.py` conversion
2. Parse `timebanck_corrected/*.tml` files for rich TimeML metadata:
   - EVENT: class
   - MAKEINSTANCE: tense, aspect, polarity, pos, modality
   - TIMEX3: type, value, temporalFunction, functionInDocument
   - SIGNAL: sid, text, offsets
3. Match entities by document name and text/offsets
4. Enrich NT documents with Timebank metadata
5. Save combined dataset as `timebankNT_combined.pkl`

## Goals / Non-Goals
**Goals:**
- Identify features that correlate with prediction difficulty
- Build a regressor to quantify difficulty at inference time
- Integrate with existing experiment infrastructure
- **Enable difficulty-aware batch ordering:** Sort pairs by predicted difficulty so easier pairs are classified first, potentially improving closure inference quality

**Non-Goals:**
- Real-time difficulty estimation during model training
- Modifying the core prediction pipeline
- Building new models specifically for difficult pairs

## Decisions

### Difficulty Metric
**Decision:** Use mean performance across ensemble (loss or margin)
- Loss: Negative log-probability of correct class
- Margin: P(correct) - P(highest incorrect)
- **Normalization:** Difficulty scores will be normalized to 0-1 range (0 = easy, 1 = hard)

**Rationale:** Using multiple models (3) and runs (2 each = 6 total) provides stable difficulty estimates. Single-run estimates are noisy due to LLM variability. Normalized scores enable consistent interpretation and threshold-based decisions.

### Feature Categories
**Decision:** Extract the following feature categories:
1. **Distance Features:** Token distance, sentence distance
2. **Pair Typology:** Event-Event, Event-Timex, Timex-Timex (one-hot)
3. **Entity Metadata:**
   - Events: class_, tense, aspect, pos, polarity, modality, nt_type
   - Timexes: timex_type, value pattern, is_dct
4. **Contextual:** Same sentence flag, nearby signal words

**Important:** Only features available at inference time (before relation is predicted) are used. Gold relation type is excluded since it's not known during inference.

**Rationale:** These features are available in the existing data structures and capture both syntactic and semantic factors.

### Feature Selection
**Decision:** Use statistical feature selection before final regressor training
- Compute Pearson/Spearman correlation with difficulty
- Apply statistical significance test (p-value threshold)
- Use mutual information or permutation importance for non-linear relationships
- Only include features passing significance threshold in final model

**Rationale:** Many features may not contribute meaningfully. Feature selection reduces overfitting and improves interpretability.

### Regressor Choice
**Decision:** Use scikit-learn RandomForestRegressor or GradientBoostingRegressor
- Tree-based models handle mixed feature types well
- Support feature importance introspection
- No feature scaling required

**Alternative considered:** Linear regression with feature engineering
**Rejected because:** Non-linear relationships between features and difficulty are expected

### Ensemble Models Selection
**Decision:** Use 3 diverse models from `models_settings.json`:
- `DeepSeek V3.2`
- `GPT OSS 120B`
- `MiniMax M2.5`

**Rationale:** Model diversity captures different failure modes, making difficulty scores more robust.

### Difficulty Metric
**Decision:** Use accuracy-based scoring (fraction of incorrect predictions across ensemble runs).
- `difficulty = 1 - (correct_count / total_runs)` where total_runs = 3 models x 2 runs = 6
- Score range: 0.0 (easy, all runs correct) to 1.0 (hard, all runs wrong)

**Rationale:** Simpler and more robust than loss-based metrics. Does not depend on confidence calibration quality.

### Data Split
**Decision:** Split the 36 NarrativeTime documents into val / big_test / small_test:
- **Excluded** (3 docs): 2 extremely large (>50K TLinks) + 1 problematic (ed980111)
- **Val set** (10 docs): randomly selected from 14 not-small docs (>1500 TLinks) — used for ensemble scoring + regressor training
- **Big test set** (4 docs): remaining not-small docs — regressor evaluation
- **Small test set** (19 docs): docs with <=1500 TLinks — regressor evaluation + main TRE experiments

**Rationale:** Val set uses larger documents for more training pairs. Small test set preserves backward compatibility with existing experiments.

### Batch Ordering Integration
**Decision:** Provide a `difficulty` batch mode for `TlinkClosure.get_next_batch()`
- Sort unlabeled pairs by predicted difficulty (ascending = easy first)
- Classify easier pairs first to establish more reliable anchors in the timeline
- Harder pairs benefit from transitive closure inferences from already-classified pairs

**Rationale:** When easier pairs are classified first with higher confidence, their transitive closure can constrain or even resolve harder pairs. This is similar to the "proximity" batch mode but uses predicted difficulty instead of graph distance.

**Integration point:** `src/tre/extraction/tlink_closure.py` - add `mode="difficulty"` option

## Risks / Trade-offs

**Risk:** Ensemble runs are expensive (6 inferences per pair)
**Mitigation:** Run difficulty labeling offline on train set only; use regressor for inference

**Risk:** Features may not generalize to new data
**Mitigation:** Use cross-validation when training regressor; evaluate on held-out test set

**Risk:** Difficulty scores may correlate with relation type, not true difficulty
**Mitigation:** Stratify analysis by relation type during correlation study

**Risk:** Difficulty-based ordering may not improve over proximity-based ordering
**Mitigation:** Compare batch modes experimentally; keep both options available

## Module Structure

```
src/tre/difficulty/
├── __init__.py
├── feature_extraction.py   # Extract features from entity pairs
├── difficulty_scorer.py    # Ensemble-based difficulty labeling
├── difficulty_regressor.py # Regressor training and inference
└── analysis.py             # Correlation analysis and feature selection
```

## API Design

```python
# Feature extraction
features = extract_pair_features(entity_a, entity_b, document)
# Returns: Dict[str, float|int|str]

# Difficulty scoring (offline)
scorer = DifficultyScorer(
    models=["DeepSeek V3.2", "GPT OSS 120B", "Qwen3 VL 235B"],
    n_runs=2
)
difficulty_scores = scorer.score_pairs(docs, pairs)
# Returns: Dict[PairKey, float] (normalized 0-1)

# Feature selection
selected_features = select_significant_features(feature_df, difficulty_scores, p_threshold=0.05)
# Returns: List[str]

# Regressor training
regressor = DifficultyRegressor()
regressor.fit(feature_matrix, difficulty_scores, selected_features)
regressor.save("models/difficulty_regressor.pkl")

# Inference
difficulty = get_pair_difficulty(entity_a, entity_b, document)
# Returns: float (0.0 = easy, 1.0 = hard)

# Batch ordering (integration with TlinkClosure)
batch = tlink_closure.get_next_batch(batch_size=50, mode="difficulty", difficulty_regressor=regressor)
# Returns: List of pairs sorted by ascending difficulty
```
