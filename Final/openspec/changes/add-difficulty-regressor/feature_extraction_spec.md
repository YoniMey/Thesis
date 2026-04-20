# Feature Extraction Module Specification

This document describes all features extracted by the `tre.difficulty.feature_extraction` module for predicting temporal relation difficulty.

## Output Structure

The `extract_pair_features(entity_a, entity_b, document)` function returns a `PairFeatures` dataclass with two output methods:

1. **`to_dict()`** - Returns raw feature values as a dictionary (for inspection/debugging)
2. **`to_feature_vector()`** - Returns 107 numeric features ready for ML models (one-hot encoded)

---

## All Features

### 1. Distance Features

| Feature | Type | Description |
|---------|------|-------------|
| `token_distance` | int | Number of tokens (words) between the two entities |
| `sentence_distance` | int | Number of sentence boundaries between entities (0 = same sentence) |
| `char_distance` | int | Number of characters between entity spans |

**Usage**: Closer entities are typically easier to relate temporally.

---

### 2. Pair Typology Features

| Feature | Type | Description |
|---------|------|-------------|
| `pair_type` | str | One of: `EVENT_EVENT`, `EVENT_TIMEX`, `TIMEX_TIMEX` |
| `is_event_event` | bool | True if both entities are Events |
| `is_event_timex` | bool | True if one is Event, one is Timex |
| `is_timex_timex` | bool | True if both entities are Timexes |

**Usage**: Different pair types have different difficulty profiles (Event-Event is typically hardest).

---

### 3. Entity A Metadata (Event)

| Feature | Type | Values | Description |
|---------|------|--------|-------------|
| `a_is_event` | bool | T/F | Whether entity A is an Event |
| `a_class` | str | OCCURRENCE, REPORTING, I_ACTION, I_STATE, STATE, ASPECTUAL, PERCEPTION | TimeML event class |
| `a_tense` | str | PAST, PRESENT, FUTURE, NONE, INFINITIVE, PRESPART, PASTPART | Grammatical tense |
| `a_aspect` | str | NONE, PERFECTIVE, PROGRESSIVE, PERFECTIVE_PROGRESSIVE | Grammatical aspect |
| `a_polarity` | str | POS, NEG | Positive or negative polarity |
| `a_pos` | str | VERB, NOUN, ADJECTIVE, OTHER | Part of speech |
| `a_modality` | str | - | Modal information (e.g., "would", "could") |
| `a_nt_type` | str | - | NarrativeTime event type |

---

### 4. Entity A Metadata (Timex)

| Feature | Type | Values | Description |
|---------|------|--------|-------------|
| `a_is_timex` | bool | T/F | Whether entity A is a Timex |
| `a_timex_type` | str | DATE, TIME, DURATION, SET | TimeML timex type |
| `a_is_dct` | bool | T/F | Whether this is the Document Creation Time |
| `a_has_value` | bool | T/F | Whether a normalized value exists |
| `a_value_pattern` | str | FULL_DATE, YEAR_MONTH, YEAR, DURATION, TIME, RELATIVE, OTHER | Pattern of the value |

---

### 5. Entity B Metadata

Same structure as Entity A (`b_is_event`, `b_class`, `b_tense`, etc.)

---

### 6. Contextual Features

| Feature | Type | Description |
|---------|------|-------------|
| `same_sentence` | bool | True if both entities are in the same sentence |
| `has_signal_between` | bool | True if temporal signal word found between entities |
| `signal_count` | int | Number of signal words between entities |
| `signals_between` | List[str] | Actual signal words found (e.g., ["before", "then"]) |
| `a_appears_first` | bool | True if entity A appears before B in text |

**Signal words detected**: before, after, during, while, when, until, since, then, later, earlier, previously, subsequently, meanwhile, simultaneously, following, preceding, prior, next, finally, initially, eventually, immediately, once, already, still, yet

---

### 7. Combined Features (Comparing A and B)

| Feature | Type | Applies To | Description |
|---------|------|------------|-------------|
| `same_tense` | bool | Event-Event | Both events have identical tense |
| `same_aspect` | bool | Event-Event | Both events have identical aspect |
| `same_class` | bool | Event-Event | Both events have identical class |
| `same_polarity` | bool | Event-Event | Both events have identical polarity |
| `same_pos` | bool | Event-Event | Both events have identical POS |
| `same_timex_type` | bool | Timex-Timex | Both timexes have identical type |
| `involves_dct` | bool | Any | Either entity is DCT |
| `both_have_values` | bool | Timex-Timex | Both timexes have normalized values |
| `tense_shift` | str | Event-Event | Tense transition (e.g., "PAST_PRESENT", "FUTURE_NONE") |

**Usage**: Same-metadata pairs may be easier/harder depending on context.

---

## Feature Vector Output (107 features)

When you call `features.to_feature_vector()`:

```python
{
    # Numeric (3)
    'token_distance': 15.0,
    'sentence_distance': 2.0,
    'char_distance': 89.0,

    # Boolean -> 0/1 (16)
    'is_event_event': 1.0,
    'is_event_timex': 0.0,
    'is_timex_timex': 0.0,
    'a_is_event': 1.0,
    'a_is_timex': 0.0,
    'a_is_dct': 0.0,
    'a_has_value': 0.0,
    'b_is_event': 1.0,
    'b_is_timex': 0.0,
    'b_is_dct': 0.0,
    'b_has_value': 0.0,
    'same_sentence': 0.0,
    'has_signal_between': 1.0,
    'signal_count': 1.0,
    'a_appears_first': 1.0,

    # Combined (8)
    'same_tense': 0.0,
    'same_aspect': 1.0,
    'same_class': 1.0,
    'same_polarity': 1.0,
    'same_pos': 0.0,
    'same_timex_type': 0.0,
    'involves_dct': 0.0,
    'both_have_values': 0.0,

    # One-hot: Event classes (8 each for A and B = 16)
    'a_class_OCCURRENCE': 1.0,
    'a_class_REPORTING': 0.0,
    # ...
    'a_class_UNKNOWN': 0.0,

    # One-hot: Tense (8 each = 16)
    'a_tense_PAST': 1.0,
    'a_tense_PRESENT': 0.0,
    # ...

    # One-hot: Aspect (5 each = 10)
    # One-hot: Polarity (3 each = 6)
    # One-hot: POS (5 each = 10)
    # One-hot: Timex types (5 each = 10)
    # One-hot: Tense shift (13)
    'tense_shift_PAST_PRESENT': 0.0,
    'tense_shift_PRESENT_PAST': 1.0,
    # ...
    'tense_shift_OTHER': 0.0,
}
```

---

## Usage in Pipeline

### Task 3 (Difficulty Scoring)
Run ensemble of 3 models × 2 runs = 6 predictions per pair. Compute difficulty score from prediction loss/margin.

### Task 4 (Correlation Analysis)
Correlate each feature with difficulty scores to find which features predict hard pairs (e.g., "sentence_distance > 2" correlates with high difficulty).

### Task 5 (Difficulty Regressor)
Train a scikit-learn regressor on `feature_vector → difficulty_score` to predict difficulty for new pairs.

### Inference
Use `get_pair_difficulty(entity_a, entity_b, document)` to get predicted difficulty for prioritizing hard pairs during extraction.

---

## API Reference

```python
from tre.difficulty import (
    extract_pair_features,      # Extract features for one pair
    extract_all_pair_features,  # Extract features for all pairs in document
    get_token_distance,         # Calculate token distance only
    get_sentence_distance,      # Calculate sentence distance only
    get_pair_typology,          # Get pair type string
    PairFeatures,               # Feature container dataclass
)

# Basic usage
features = extract_pair_features(entity_a, entity_b, document)
raw_dict = features.to_dict()           # For inspection
ml_vector = features.to_feature_vector() # For ML models (107 features)

# Bulk extraction
all_features = extract_all_pair_features(document)
```
