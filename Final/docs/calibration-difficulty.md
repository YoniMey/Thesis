# Calibration & Difficulty — `src/tre/calibration/` and `src/tre/difficulty/`

Post-hoc confidence calibration and pair-level difficulty estimation.

---

## Calibration — `src/tre/calibration/isotonic.py`

### What it does

Trains an isotonic regression model that maps raw LLM confidence scores to calibrated probabilities of correctness:

```
raw_confidence (0–100) → P(prediction is correct) (0–1)
```

This is post-hoc calibration: it does not change the LLM's predictions, only reweights the confidence. Used to:
- Filter low-confidence predictions below a threshold (`confidence_threshold`)
- Weight contradictions in the ILP solver (`ilp_confidence` mode)

### `CalibrationDataset`

```python
@dataclass
CalibrationDataset:
    raw_scores: np.ndarray   # shape (N,), floats in [0, 1] (after _to_probability)
    labels: np.ndarray       # shape (N,), int {0: wrong, 1: correct}
    meta: List[Dict]         # per-point metadata for debugging
```

### Key functions

```python
_to_probability(raw_score: Union[int, float, None]) -> Optional[float]
# Normalizes score to [0, 1]:
# None → None
# 0–1 → unchanged
# 0–100 → divided by 100

extract_calibration_dataset(
    doc_results: Dict[str, DocumentResult],
    subset: bool = False,
    ignore_gold_unknown: bool = True,
) -> CalibrationDataset
# Builds (raw_score, label) pairs from a set of DocumentResult objects.
# label=1 if predicted relation matches gold, 0 otherwise.
# ignore_gold_unknown=True: skips pairs where gold is UNKNOWN.
```

### `IsotonicCalibrator`

```python
calibrator = IsotonicCalibrator()
calibrator.fit(calibration_dataset: CalibrationDataset)
# Trains sklearn.isotonic.IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)

prob = calibrator.predict(raw_score: float) -> float
# Returns calibrated P(correct) for a single score.

calibrator.evaluate(dataset: CalibrationDataset) -> Dict
# Returns ECE (Expected Calibration Error) before and after calibration,
# plus reliability diagram data.

calibrator.save(path: str)
calibrator.load(path: str)  # or use load_calibrator(path)
```

```python
from tre.calibration.isotonic import load_calibrator

cal = load_calibrator("calibrations/isotonic_calibrator_GPT OSS 120B_batch.pkl")
p = cal.predict(75)  # raw score 75 → calibrated probability
```

### How calibrators are trained (Exp 2)

- 4 calibrators: {DeepSeek V3.2, GPT OSS 120B} × {batch mode, closure mode}
- Trained on first 7 val docs, tested on last 3 val docs
- Saved to `calibrations/isotonic_calibrator_{model}_{mode}.pkl`
- **Final experiments use batch calibrators only**

---

## Difficulty — `src/tre/difficulty/pair/`

Pair-level difficulty estimation: how hard is it for the LLM to classify a given entity pair?

**Core idea:** difficulty = 1 − (fraction of correct predictions across ensemble runs)

A pair is "easy" if the LLM consistently predicts the right answer; "hard" if it's uncertain or often wrong.

---

### feature_extraction.py — `PairFeatures`

Feature engineering for entity pairs. Used as input to the difficulty regressor.

```python
@dataclass
PairFeatures:
    # Distance features
    token_distance: int          # number of tokens between entities
    sentence_distance: int       # number of sentences between entities
    char_distance: int           # character distance between entity spans

    # Pair type
    pair_type: str               # "EVENT_EVENT", "EVENT_TIMEX", "TIMEX_TIMEX"

    # Entity A attributes
    a_class: str                 # Event class (OCCURRENCE, STATE, ...) or None
    a_tense: str                 # PAST, PRESENT, FUTURE, NONE, ...
    a_aspect: str                # SIMPLE, PROGRESSIVE, PERFECTIVE, ...
    a_polarity: str              # POS, NEG
    a_pos: str                   # VERB, NOUN, ADJECTIVE, ...
    a_timex_type: str            # DATE, TIME, DURATION, SET, or None

    # Entity B attributes (same fields prefixed with b_)
    b_class: str
    b_tense: str
    # ... etc.

    # Contextual features
    same_sentence: bool
    has_signal_between: bool
    signal_count: int
    signals_between: List[str]   # signal word texts
    same_tense: bool
    same_aspect: bool
    tense_shift: bool            # tense changes between entities
    involves_dct: bool           # one entity is the document creation time

    def to_dict(self) -> dict: ...  # serializes to dict
```

**Constants used for encoding:**
`EVENT_CLASSES`, `TENSE_VALUES`, `ASPECT_VALUES`, `TIMEX_TYPES`, `SIGNAL_WORDS`

---

### difficulty_scorer.py — `DifficultyScorer`

Runs an ensemble of LLM models multiple times to estimate difficulty empirically.

```python
DifficultyScorer(
    models: List[str],          # e.g., ["DeepSeek V3.2", "GPT OSS 120B", "Qwen3.5 27B"]
    n_runs: int = 2,            # runs per model
    start_point: bool = True,
    max_batches_per_doc: int = 40,
)
```

**Methods:**

```python
scorer.estimate_cost(
    docs: List[Document],
    batch_size: int,
    max_batches: int,
    model_costs: Dict[str, float],  # cost per 1K tokens
) -> Dict
# Estimates API cost before running.

scorer.compute_scores(docs: List[Document]) -> Dict[Tuple, float]
# Runs all models × n_runs on docs.
# Returns: {(doc_name, source_id, target_id): difficulty_score}
# difficulty_score = 1.0 - (correct_count / total_runs)
# 0.0 = always correct (easy), 1.0 = always wrong (hard)
```

Used in Exp 1 (Phase 0, already done). Results saved to `results/difficulty_scores/difficulty_scores.pkl`.

---

### strategy.py — `DifficultyStrategy`

Provides difficulty scores to `TlinkClosure` for easy-first batch ordering.

```python
DifficultyStrategy(
    mode: Literal["oracle", "model", "precomputed"],
    doc_result: DocumentResult = None,      # for oracle mode
    model = None,                           # for model mode (trained regressor)
    embedder = None,                        # for model mode (sentence embedder)
    features: Dict = None,                  # for model mode (PairFeatures)
    document: Document = None,
    scores: Dict = None,                    # for precomputed mode
    default_score: float = 0.5,
)
```

**Modes:**

| Mode | How difficulty is computed |
|------|---------------------------|
| `oracle` | From known results: 1.0 if wrong, 1 − calibrated_confidence if correct |
| `model` | From trained `CombinedDifficultyModel` (structural features + sentence embeddings) |
| `precomputed` | From pre-loaded scores dict (output of `DifficultyScorer.compute_scores`) |

**Method:**

```python
strategy.compute_scores(tlinks_closure: TlinkClosure) -> Dict[Tuple[int, int], float]
# Returns: {(entity_idx_a, entity_idx_b): difficulty_score}
# Used by TlinkClosure.set_difficulty_scorer() to order batches easy-first.
```

---

### Combined difficulty model (Exp 1)

Exp 1 trains a combined model using:
1. Structural features (`PairFeatures` → 22 selected features → `GradientBoostingRegressor`)
2. Sentence embeddings of entity text spans (`all-MiniLM-L6-v2`)
3. Combined model (`train_combined_model`) that fuses both

Saved to: `results/difficulty_scores/combined_model.pt`

Loaded in the notebook for Exp 6 (difficulty batch ordering):
```python
from tre.difficulty.pair.embedding_model import load_combined_model

combined_model, checkpoint = load_combined_model("results/difficulty_scores/combined_model.pt")
```

---

## Interaction with the pipeline

```
IterativeTLinkExtractor
    │
    ├── configure_dspy_llm("GPT OSS 120B")
    │
    ├── TlinkClosure.set_difficulty_scorer(DifficultyStrategy(...))
    │       └── DifficultyStrategy.compute_scores(closure)
    │               → Dict[(idx_a, idx_b), score]
    │
    ├── Orders batches: sort pairs by score ascending (easy first)
    │
    ├── For each batch: BatchTLinkPredictor → List[TLink] with confidence_score
    │
    ├── TlinkClosure.calibrate_all_tlinks()
    │       └── IsotonicCalibrator.predict(raw_score) → calibrated_confidence_score
    │
    └── If contradiction: TemporalILP.solve() weighted by calibrated_confidence_score
```
