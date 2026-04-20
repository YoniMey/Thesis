# Extraction & Prediction — `src/tre/extraction/`

LLM-based temporal link prediction via DSPy, and evaluation metrics.

---

## dspy_tlinks.py

### `configure_dspy_llm`

```python
configure_dspy_llm(model_label: str = None, stream: bool = False,
                   openrouter_client: bool = False) -> bool
```

Configures the DSPy framework with a language model defined in `config/models_settings.json`.

- Reads `model_name`, `api_base_url`, `temperature`, `max_tokens`, `api_key_name`, `provider` from config.
- API key is loaded from environment variable (name specified in config).
- `openrouter_client=True` uses `OpenRouterClient` wrapper instead of `dspy.LM` (for streaming/provider routing).
- Disables DSPy disk and memory caches.

```python
from tre.extraction.dspy_tlinks import configure_dspy_llm

configure_dspy_llm("GPT OSS 120B")             # use dspy.LM
configure_dspy_llm("DeepSeek V3.2", stream=True, openrouter_client=True)
```

---

### DSPy Signatures

Two `dspy.Signature` classes define the LLM task format:

**`BatchTLinkClassificationSignature`** — general temporal link classification:
- Input fields: `marked_text`, `entities_pairs`, `guidelines`
- Output fields: `timeline_analysis` (chain-of-thought), `temporal_relationships` (JSON Lines)

**`BatchStartPointClassificationSignature`** — start-point mode (3-way: BEFORE/AFTER/SIMULTANEOUS):
- Same I/O structure, but prompts focus on event start/onset times.

The `marked_text` field is the document text with `<entity(id)>` markers inserted around entities. `entities_pairs` is a formatted list of pairs to classify in this batch.

---

### `BatchTLinkPredictor`

Direct batch-mode prediction. Predicts all given entity pairs at once (no closure).

```python
predictor = BatchTLinkPredictor(start_point=True)
result = predictor(
    marked_text=doc.marked_text,
    entity_pairs=doc.get_pairs_for_classification(formatted=True),
    guidelines=guidelines_text,
    batch_size=50
)
# result: List[TLink]
```

- Splits pairs into batches of `batch_size`, calls LLM for each batch.
- Parses JSON Lines output. Maps relation strings to `Relations` enum.
- Returns `TLink` objects with `confidence_score` populated.

---

### `IterativeTLinkExtractor`

Closure-based iterative extraction. Predicts relations one batch at a time, updating the closure after each batch so earlier predictions inform later ones.

```python
extractor = IterativeTLinkExtractor(
    start_point=True,
    conflict_resolution="accumulate",     # or "confidence"
    batch_mode="proximity",               # ordering strategy
    contradiction_solver="ilp_confidence",# or "ilp", "naive"
    confidence_calibrator=calibrator,
    confidence_threshold=0.0,
    difficulty_scorer_factory=None,
)
result = extractor(document=doc, guidelines=guidelines_text, batch_size=50)
# result: List[TLink]
```

**Batch ordering strategies** (`batch_mode`):
- `"connectivity"` — highest graph connectivity first (default)
- `"proximity"` — smallest text distance first
- `"difficulty"` — lowest predicted difficulty first (requires `difficulty_scorer_factory`)
- `"random"` — random order

**Conflict resolution** (`conflict_resolution`):
- `"accumulate"` — accumulate all predictions; resolve contradictions at end
- `"confidence"` — prefer higher-confidence prediction when conflict arises

**Contradiction solver** (`contradiction_solver`):
- `"ilp"` — ILP without confidence weighting
- `"ilp_confidence"` — ILP weighted by calibrated confidence (recommended)
- `"naive"` — simple fallback (keep first prediction)

---

## results.py

### `DocumentResult`

Stores all predictions and metrics for a single document.

```python
DocumentResult(
    doc: Document,
    model: str,
    batch_size: int,
    optimized_path: str = None,
    save_dir_path: str = None,
    start_point: bool = False
)
```

**Key attributes after `.compute_all()`:**
- `.predicted_tlinks` — `List[TLink]` predicted by the model
- `.confusion_matrix` — `Dict[(gold_rel, pred_rel), count]`
- `.metrics` — dict with `accuracy`, `f1_macro`, `f1_micro`, `precision_macro`, `recall_macro`, `per_relation`
- `.execution_time` — wall-clock time for this document

**Methods:**
```python
dr.compute_all()
# Computes confusion matrix and metrics from predicted_tlinks vs doc.tlinks.

dr.to_json() -> dict
# Serializable dict for saving to disk.
```

---

### `ExperimentResults`

Aggregates `DocumentResult` across all documents in an experiment.

```python
er = ExperimentResults(doc_results: Dict[str, DocumentResult], ...)
er.compute_all()
# Aggregates confusion matrices and computes aggregate metrics.

er.save_result_object(path)  # saves pickle
er.to_json()                 # returns dict for JSON
```

**Key attributes after `.compute_all()`:**
- `.doc_results` — `Dict[doc_name, DocumentResult]`
- `.aggregate_metrics` — weighted aggregate across all documents
- `.total_execution_time`

---

### Metric functions

```python
calculate_metrics_with_sklearn(
    y_gold: List[str], y_pred: List[str], labels: List[str]
) -> Dict
# Returns: accuracy, f1_macro, f1_micro, precision_macro, recall_macro,
#          precision_micro, recall_micro, per_relation (per-class dict)

get_aligned_lists(
    gold_tlinks: List[TLink], predicted_tlinks: List[TLink],
    start_point: bool = False, subset: bool = False
) -> Tuple[List[str], List[str]]
# Aligns gold and predicted TLinks by (source, target) pair.
# Returns (y_gold, y_pred) string lists for sklearn metrics.

compute_confusion_matrix(
    predicted_tlinks: List[TLink], gold_tlinks: List[TLink],
    top_k: int = 1, subset: bool = False, start_point: bool = False
) -> Dict[Tuple[str, str], int]
# Dict keyed by (gold_relation_name, predicted_relation_name) → count.

compute_metrics_from_matrix(confusion_matrix, start_point=False) -> Dict
# Computes accuracy, macro/micro F1 from a confusion matrix dict.

aggregate_confusion_matrices(doc_results: Dict[str, DocumentResult]) -> Dict
# Sums confusion matrices across documents and recomputes aggregate metrics.
```

---

## Typical usage pattern

```python
from tre.extraction.dspy_tlinks import configure_dspy_llm, IterativeTLinkExtractor
from tre.extraction.results import DocumentResult, ExperimentResults
from tre.utils.data_utils import load_dataset, split_dataset
from tre.calibration.isotonic import load_calibrator

# 1. Configure LLM
configure_dspy_llm("GPT OSS 120B")

# 2. Load data
docs = load_dataset()
splits = split_dataset(docs)

# 3. Load calibrator (optional)
calibrator = load_calibrator("calibrations/isotonic_calibrator_GPT OSS 120B_batch.pkl")

# 4. Create extractor
extractor = IterativeTLinkExtractor(
    start_point=True,
    batch_mode="proximity",
    contradiction_solver="ilp_confidence",
    confidence_calibrator=calibrator,
)

# 5. Run on documents (via experiments_utils for caching & batching)
from experiments_utils import run_tlinks_extraction
results = run_tlinks_extraction(
    docs=splits["small_test"],
    model="GPT OSS 120B",
    batch_size=50,
    start_point=True,
    save_dir_path="results/exp8_primary",
)

# 6. Inspect
print(results.aggregate_metrics["f1_macro"])
for doc_name, dr in results.doc_results.items():
    print(doc_name, dr.metrics["accuracy"])
```
