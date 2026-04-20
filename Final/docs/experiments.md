# Experiments — `experiments/`

Orchestration of all TRE experiments. The active notebook is `run_experiments_final.ipynb`; `run_experiments.ipynb` is the **old version** and should not be used.

---

## Notebook structure — `run_experiments_final.ipynb`

### Setup (cells 0–7)

```python
from tre.utils.data_utils import load_dataset, split_dataset
from tre.calibration.isotonic import load_calibrator
from experiments_utils import (
    run_tlinks_extraction, run_pairs_classification,
    run_isolation_experiment, run_isotonic_calibration,
    run_conflict_resolution_comparison, run_batch_mode_comparison,
    run_threshold_sweep, run_baseline_experiments,
    run_ablation_study, run_oracle_batch_ordering,
    run_document_difficulty_training, run_document_difficulty_evaluation,
)

# Load datasets
docs = load_dataset()  # timebankNT_start_point.pkl (default)
splits = split_dataset(docs, val_size=10)
val_docs  = splits["val"]                              # 10 docs
test_docs = splits["big_test"] + splits["small_test"] # 23 docs
matres_docs_dict = load_dataset("data/datasets/matres_platinum.pkl")

# Global config
PRIMARY_MODEL   = "GPT OSS 120B"
SECONDARY_MODEL = "DeepSeek V3.2"
BATCH_SIZE      = 50
START_POINT     = True
```

### Experiment phases

| Phase | Experiments | Data | Purpose |
|-------|------------|------|---------|
| Phase 0 (DONE) | Exp 1, 2 | val | Difficulty scorer + calibration training |
| Phase 1 | Exp 3 | val | Config: best conflict resolution method |
| Phase 2 | Exp 4 | test + MATRES | Baseline pairs prediction |
| Phase 3 | Exp 5 | test | Validate oracle batch ordering |
| Phase 4 | Exp 6 | val | Config: best batch ordering mode |
| Phase 5 | Exp 7 | val | Config: best confidence threshold |
| Phase 6 | Exp 8 | test + MATRES | Full pipeline (final inference) |
| Phase 7 | Exp 9 | test | Ablation study |
| Post | Exp 1b, 10, 11, 12 | val/test | Document difficulty, isolation, cross-dataset |

The notebook has **decision cells** between config experiments:
```python
# ╔══════════════════════════════════════╗
# ║  DECISION: Set best config           ║
BEST_CONTRADICTION_SOLVER = "ilp_confidence"
BEST_BATCH_MODE           = "proximity"
BEST_THRESHOLD            = 0.0
USE_CALIBRATOR            = True
```

---

## experiments_utils.py — all functions

### Core experiment runners

#### `run_tlinks_extraction`

Closure-based extraction (iterative LLM + transitive closure). Used in Exp 8 (full pipeline).

```python
run_tlinks_extraction(
    docs: List[Document],
    model: str,
    batch_size: int = 50,
    optimized_path: str = None,
    save_dir_path: str = None,
    start_point: bool = False,
    batch_mode: Literal["connectivity", "proximity", "difficulty", "random"] = "connectivity",
    contradiction_solver: Literal["ilp", "ilp_confidence", "naive"] = "ilp",
    conflict_resolution: Literal["accumulate", "confidence"] = "accumulate",
    confidence_calibrator = None,
    confidence_threshold: float = 0.0,
    difficulty_scorer_factory = None,
    skip_existing: bool = True,
) -> ExperimentResults
```

- Saves per-document cache files in `save_dir_path/` to avoid re-computation on re-run.
- `skip_existing=True` loads cached results if the file already exists.
- Returns `ExperimentResults` with all document results aggregated.

#### `run_pairs_classification`

Direct pairwise prediction without iterative closure. Used in Exp 4 (baseline).

```python
run_pairs_classification(
    docs: List[Document],
    model: str,
    batch_size: int = 50,
    save_dir_path: str = None,
    start_point: bool = False,
    contradiction_solver: str = "ilp",
    conflict_resolution: str = "accumulate",
    confidence_calibrator = None,
    confidence_threshold: float = 0.0,
    skip_existing: bool = True,
) -> ExperimentResults
```

Note: when `only_known_pairs=True` (used for MATRES), pair filtering happens before batching so `batch_size` applies to labeled pairs.

#### `run_isotonic_calibration`

Trains isotonic regression calibrators from existing experiment results.

```python
run_isotonic_calibration(
    train_doc_results: Dict[str, DocumentResult],
    test_doc_results: Dict[str, DocumentResult],
    save_path: str,
    mode: Literal["batch", "closure"] = "batch",
) -> IsotonicCalibrator
```

#### `run_isolation_experiment`

Analyzes prediction of isolated entity relations (entities with high UNKNOWN ratio).

```python
run_isolation_experiment(
    docs: List[Document],
    model: str,
    ...
) -> ExperimentResults
```

---

### Config selection runners (val-set)

#### `run_conflict_resolution_comparison` — Exp 3

Compares ILP, ILP+confidence, and confidence-only conflict resolution on val docs.

```python
run_conflict_resolution_comparison(
    docs, model, batch_size, confidence_calibrator,
    save_dir_path, start_point,
) -> Dict[str, ExperimentResults]
# Keys: "ilp", "ilp_confidence", "confidence"
```

#### `run_batch_mode_comparison` — Exp 6

Compares `proximity`, `difficulty`, `connectivity` ordering strategies.

```python
run_batch_mode_comparison(
    docs, model, batch_size, contradiction_solver, conflict_resolution,
    confidence_calibrator, difficulty_scorer_factory,
    save_dir_path, start_point,
) -> Dict[str, ExperimentResults]
```

#### `run_threshold_sweep` — Exp 7

Sweeps confidence thresholds `[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]`.

```python
run_threshold_sweep(
    docs, model, batch_size, batch_mode, contradiction_solver,
    conflict_resolution, confidence_calibrator,
    thresholds: List[float],
    difficulty_scorer_factory, save_dir_path, start_point,
) -> Dict[float, ExperimentResults]
```

---

### Inference runners

#### `run_baseline_experiments` — Exp 4

Runs pairs classification across multiple model × dataset combinations.

```python
run_baseline_experiments(
    documents_to_run: Dict[str, List[Document]],
    models: List[str],
    batch_size, start_point, contradiction_solver,
    conflict_resolution, save_dir_path,
) -> Dict[str, Dict[str, ExperimentResults]]
# Returns: results[model_label][dataset_key]
```

#### `run_oracle_batch_ordering` — Exp 5

Validates that oracle-ordered batches outperform random ordering.

```python
run_oracle_batch_ordering(
    docs, baseline_results: ExperimentResults,
    model, batch_size, contradiction_solver,
    conflict_resolution, save_dir_path, start_point,
) -> Dict[str, ExperimentResults]
# Keys: "oracle", "random"
```

#### `run_ablation_study` — Exp 9

Ablates each pipeline component individually.

```python
run_ablation_study(
    docs, model, batch_size,
    batch_mode, contradiction_solver, conflict_resolution,
    confidence_calibrator, confidence_threshold,
    difficulty_scorer_factory,
    exp8_results: ExperimentResults,
    save_dir_path, start_point,
) -> Dict[str, ExperimentResults]
# Keys: "A_random_order", "B_naive_solver", "C_raw_confidence", "D_no_threshold", "full"
```

---

### Post-analysis runners

#### `run_document_difficulty_training` — Exp 1b

Trains a document-level difficulty predictor.

```python
run_document_difficulty_training(
    docs, models, n_pairs_runs, n_closure_runs,
    existing_pairs_results, batch_size, batch_mode,
    contradiction_solver, conflict_resolution, save_dir_path,
) -> DocumentDifficultyAnalyzer
```

#### `run_document_difficulty_evaluation` — Exp 10

Evaluates document difficulty predictions vs. actual experiment performance.

```python
run_document_difficulty_evaluation(
    analyzer: DocumentDifficultyAnalyzer,
    test_docs: Dict[str, Document],
    baseline_results: ExperimentResults,
    pipeline_results: ExperimentResults,
    metric: str = "f1_macro",
) -> Dict
```

---

### Utility functions

```python
get_predictor(
    mode: Literal["closure", "pairs"] = "closure",
    optimized_path: str = None,
    start_point: bool = False,
    conflict_resolution: str = "accumulate",
    confidence_calibrator = None,
    confidence_threshold: float = 0.0,
    batch_mode: str = "connectivity",
    difficulty_scorer_factory = None,
    contradiction_solver: str = "ilp",
) -> Union[IterativeTLinkExtractor, BatchTLinkPredictor]

get_safe_model_name(model_label: str) -> str
# "GPT OSS 120B" → "GPT_OSS_120B" for filenames

save_pickle(data: Any, filepath: Path)
# Saves pickle with automatic parent dir creation.

load_nt_types_from_jsonl(jsonl_path: str = None) -> Dict[str, Dict[str, str]]
# Loads NarrativeTime event type annotations.
```

---

## Caching pattern

All `run_*` functions cache per-document results as pickle files. With `skip_existing=True` (default), cached files are loaded instead of re-running the LLM. This means:

- Partial runs can be resumed safely.
- Changing parameters requires a new `save_dir_path`.
- Cache files are `DocumentResult` pickle objects.

```
results/
├── exp4_baseline/
│   ├── GPT_OSS_120B/
│   │   ├── ABC19980108.1830.0711.pkl
│   │   └── ...
│   └── DeepSeek_V3.2/
│       └── ...
└── exp8_primary/
    └── ...
```
