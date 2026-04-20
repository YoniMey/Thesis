# CLAUDE.md — TRE Research System

## Agent Workflow Guidelines

### Before doing anything

1. **Plan first** — Write out the steps you will take before executing them. State which files you will read, what you will change, and why.
2. **Ask the user first** — If a question is quick and the user can answer in one sentence (e.g., "Which dataset?", "Should I preserve old behavior?"), ask rather than searching or running commands. The user's answer is faster and more reliable than exploration.
3. **Narrate as you go** — After each step, briefly confirm what you did and what you found before moving to the next.
4. **Update docs** — If you change architecture, add a class, rename a method, or alter a module's behavior, update the relevant `docs/*.md` file as part of the same task.
5. **Tests** — Only add tests when explicitly asked. If asked, explain what the test covers before writing it.
6. **Do not speculate** — Do not `grep` or run commands for things the user can answer directly.

### When stuck on a bug or issue

- **Stop and explain the problem** clearly: what you expected, what happened instead, what you've tried.
- Do not silently try three different approaches. After two failed attempts, explain the situation and ask the user for guidance.
- If the error message is cryptic, quote it verbatim and explain your hypothesis about its cause before trying a fix.

### Sub-agent code review

When spawning or acting as a sub-agent to review new code:
- State upfront: "I will review X by reading [file list], then check for [specific concerns]."
- Check: correctness of logic, consistency with existing patterns, edge cases, backward compatibility with pickle files (old module paths).
- Report findings section by section. Do not silently approve.
- Suggest tests only if the user asked for them.

---

## Important Version Notes

- **Current notebook**: `experiments/run_experiments_final.ipynb` — this is the active experiment file.
  `experiments/run_experiments.ipynb` is the **old version**, do not use or reference it.
- **Current dashboard**: `experiments_dashboard/` — this is the active React app. It has per-experiment pages organized under `src/pages/{analysis,config,inference,preparatory}/`.
  `dashboard/` is the **old version** — do not use, reference, or modify it. When the user says "dashboard" they always mean `experiments_dashboard/`.

---

## Project Overview

**Temporal Relation Extraction (TRE)** research system. Predicts temporal relationships (TLinks) between events and time expressions in text using LLMs via DSPy. Input: TimeML-annotated documents. Output: directed temporal relations (BEFORE, AFTER, SIMULTANEOUS, INCLUDES, IS_INCLUDED, UNKNOWN/VAGUE).

### Prediction modes
- **Closure mode**: iterative LLM prediction + transitive closure reasoning + contradiction resolution
- **Pairs mode**: direct pairwise LLM prediction, then optional post-hoc closure
- **Start-point mode**: simplified 3-way relation (BEFORE/AFTER/SIMULTANEOUS), focusing on event onset — **this is the mode used in all final experiments**

### Experiment flow (run_experiments_final.ipynb)
```
Phase 0 (done): Exp 1 (difficulty scorer training) + Exp 2 (calibration training)
Phase 1:        Exp 3 (conflict resolution config selection, on val)
Phase 2:        Exp 4 (baseline pairs prediction, on test + MATRES)
Phase 3:        Exp 5 (oracle batch ordering validation, on test)
Phase 4:        Exp 6 (batch ordering mode selection, on val)
Phase 5:        Exp 7 (confidence threshold sweep, on val)
Phase 6:        Exp 8 (full pipeline, on test + MATRES)
Phase 7:        Exp 9 (ablation study, on test)
Post-analysis:  Exp 1b, 10 (document difficulty), 11 (isolation analysis), 12 (cross-dataset comparison)
```

---

## Table of Contents

| Section | Detail Doc | What it covers |
|---------|-----------|----------------|
| Domain layer | [docs/domain.md](docs/domain.md) | Entities, Document, TLink, Relations, parser, TlinkClosure, ILP |
| Extraction & prediction | [docs/extraction.md](docs/extraction.md) | DSPy LLM integration, prediction, results/metrics |
| Data & datasets | [docs/data.md](docs/data.md) | Dataset files, raw sources, construct_datasets.py, data format |
| Experiments | [docs/experiments.md](docs/experiments.md) | experiments_utils.py functions, notebook structure, caching |
| Dashboard | [docs/dashboard.md](docs/dashboard.md) | experiments_dashboard app, pages, sync_experiments_data.py |
| Calibration & difficulty | [docs/calibration-difficulty.md](docs/calibration-difficulty.md) | IsotonicCalibrator, DifficultyScorer, PairFeatures |

---

## Project Structure

```
project-root/
├── src/tre/                         # Main Python package
│   ├── domain/                      # Core data structures & reasoning
│   │   ├── entities.py              # Entity, Event, Timex, Signal, TLink, EventInstance
│   │   ├── document.py              # Document (container + closure creation)
│   │   ├── parser.py                # TimeML XML → Document
│   │   ├── temporal_relations.py    # Relations enum, algebra
│   │   ├── tlink_closure.py         # TlinkClosure (transitive closure + confidence)
│   │   └── temporal_ilp.py          # TemporalILP (contradiction resolution via ILP)
│   ├── extraction/                  # LLM extraction & evaluation
│   │   ├── dspy_tlinks.py           # BatchTLinkPredictor, IterativeTLinkExtractor
│   │   └── results.py               # DocumentResult, ExperimentResults, metrics
│   ├── calibration/
│   │   └── isotonic.py              # IsotonicCalibrator
│   ├── difficulty/pair/
│   │   ├── feature_extraction.py    # PairFeatures dataclass
│   │   ├── difficulty_scorer.py     # DifficultyScorer (ensemble)
│   │   └── strategy.py              # DifficultyStrategy (oracle/model/precomputed)
│   └── utils/
│       ├── data_utils.py            # load_dataset, split_dataset, LegacyUnpickler
│       └── openrouter_client.py     # OpenRouter API client
├── experiments/
│   ├── run_experiments_final.ipynb  # ← CURRENT active notebook
│   ├── run_experiments.ipynb        # OLD version — ignore
│   └── experiments_utils.py         # All experiment orchestration functions
├── data/
│   ├── datasets/                    # .pkl files (Dict[str, Document])
│   ├── raw/                         # Raw TML files, MATRES, MATRES-Platinum, etc.
│   ├── guidelines/                  # LLM prompt guidelines
│   └── construct_datasets.py        # Builds all 8 dataset pkls
├── results/                         # Saved results (JSON + pickle)
├── experiments_dashboard/           # ← CURRENT React visualization app
│   ├── src/
│   │   ├── pages/
│   │   │   ├── analysis/            # Exp9, 10, 11, 12 pages
│   │   │   ├── config/              # Exp3, 6, 7 pages
│   │   │   ├── inference/           # Exp4, 8 pages
│   │   │   └── preparatory/         # Exp1, 2 pages
│   │   ├── components/              # Reusable UI + chart components
│   │   └── App.jsx
│   └── sync_experiments_data.py     # Generates data files for dashboard
├── dashboard/                       # OLD dashboard — do not use
├── config/
│   └── models_settings.json         # LLM model definitions
└── docs/                            # Deep-dive documentation
```

---

## All Classes and Functions — Quick Reference

### `src/tre/domain/entities.py`
- `Entity(id, text, offsets, tieval_entity)` — base class; `__hash__`, `__eq__`, `format_str()`
- `Signal(id, text, offsets, dict_format)` — temporal signal word
- `Timex(id, text, offsets, type, value, is_dct, ...)` — DATE/TIME/DURATION/SET; `.to_dict()`
- `Event(id, text, offsets, class_, tense, pos, ...)` — `.add_instance()`, `.get_instance_by_eiid()`, `.to_dict()`
- `EventInstance(eiid, event, tense, aspect, polarity, pos, modality)` — dataclass; auto-registers with parent Event
- `TLink(source, target, relation, id, ...)` — `TLink.get_id(src, tgt, rel)`, `.format_str()`

### `src/tre/domain/temporal_relations.py`
- `Relations` (enum.Flag) — BEFORE, AFTER, SIMULTANEOUS, INCLUDES, IS_INCLUDED, UNKNOWN, CONTRADICTION
- `all_relations(include_unknown, start_point)` — list of valid relations
- `get_relation(rel)` — str/int → Relations
- `get_relation_string(relation)` — Relations → str
- `get_inverse_relation(relation)` — BEFORE↔AFTER, INCLUDES↔IS_INCLUDED
- `get_separate_relations(relation, ...)` — split bitflag into components
- `is_sub_relation(sub, container)` — bitwise containment check

### `src/tre/domain/document.py`
- `Document(name, text, entities, tlinks, ...)` — main container
  - `.entities`, `.timexs`, `.events`, `.signals`, `.tlinks`, `.dct`
  - `.create_closure()` → `TlinkClosure`
  - `.is_isolated(entity, threshold)` → bool
  - `.get_pairs_for_classification(all_pairs, formatted)` → pair list
  - `.to_dspy_format(task, guidelines)` → `dspy.Example`
  - `.to_dict()` → serializable dict

### `src/tre/domain/parser.py`
- `from_timeml_file(file_path)` → `(doc_name, text, entities, tlinks, language)`
- Auto-detects TimeBank vs NT format; handles malformed XML

### `src/tre/domain/tlink_closure.py`
- `TlinkClosure(entities, tlinks, start_point, ...)` — closure computation
  - `.calculate_closure()` — fills `all_tlinks`
  - `.get_tlinks(relation_mode)` — filter by single/multi/UNKNOWN/all
  - `.set_difficulty_scorer(scorer)` — inject difficulty
  - `.calibrate_all_tlinks()` — apply calibration
  - `.initial_tlinks`, `.added_tlinks`, `.all_tlinks`, `.contradiction`
- `Chain` — transitivity rule representation
- `Trace` — provenance enum (initial/added/closure/contradiction/locked/fallback)

### `src/tre/domain/temporal_ilp.py`
- `TemporalILP(lookup_table, entity_to_idx, ...)` — ILP contradiction resolver
  - `.set_problem(matrix, contradiction_dict, confidence_weights)`
  - `.solve(solver_name, time_limit, verbose)`
  - `.get_corrected_tlinks()` → TLink objects

### `src/tre/extraction/dspy_tlinks.py`
- `configure_dspy_llm(model_label, stream, openrouter_client)` — sets up DSPy from config
- `BatchTLinkPredictor.__call__(marked_text, entity_pairs, guidelines, batch_size)`
- `IterativeTLinkExtractor` — iterative closure extraction; ordering: connectivity/proximity/difficulty/random

### `src/tre/extraction/results.py`
- `DocumentResult(doc, model, batch_size, ...)` — `.compute_all()` → metrics
- `ExperimentResults` — `.compute_all()`, `.save_result_object()`, `.to_json()`
- `calculate_metrics_with_sklearn(y_gold, y_pred, labels)` → accuracy, F1, precision, recall
- `compute_confusion_matrix(predicted, gold, ...)` → Dict[Tuple[rel, rel], count]
- `aggregate_confusion_matrices(doc_results)` → aggregated metrics

### `src/tre/calibration/isotonic.py`
- `IsotonicCalibrator` — isotonic regression on (raw_score, label); computes ECE, reliability diagrams
- `load_calibrator(path)` — loads saved calibrator

### `src/tre/difficulty/pair/feature_extraction.py`
- `PairFeatures` (dataclass) — 40+ features: token/sentence/char distance, pair_type, tense, aspect, signals, etc.; `.to_dict()`

### `src/tre/difficulty/pair/difficulty_scorer.py`
- `DifficultyScorer(models, n_runs, start_point, ...)` — ensemble difficulty via repeated LLM runs
  - difficulty = 1 − (correct_count / total_runs)
  - `.estimate_cost(docs, ...)`, `.compute_scores(docs)`

### `src/tre/difficulty/pair/strategy.py`
- `DifficultyStrategy(mode, ...)` — oracle / model / precomputed
  - `.compute_scores(tlinks_closure)` → Dict[Tuple[int,int], float]

### `src/tre/utils/data_utils.py`
- `load_dataset(path)` — loads pickle with `LegacyUnpickler`
- `split_dataset(docs, val_size, ...)` → dict: val/big_test/small_test/excluded
- `create_batch_examples(documents, batch_size, ...)` → list of `dspy.Example`
- `align_tlinks_across_documents(docs)` — cross-dataset TLink alignment
- `LegacyUnpickler` — backward-compatible pickle loader

### `experiments/experiments_utils.py` — Active functions
- `run_tlinks_extraction(docs, model, batch_size, ...)` → `ExperimentResults` — closure mode
- `run_pairs_classification(docs, model, batch_size, ...)` → `ExperimentResults` — pairs mode
- `run_isotonic_calibration(...)` — trains and applies calibration
- `run_isolation_experiment(...)` — isolated entity detection
- `run_conflict_resolution_comparison(...)` — Exp 3: ILP/confidence comparison
- `run_batch_mode_comparison(...)` — Exp 6: ordering strategy comparison
- `run_threshold_sweep(...)` — Exp 7: confidence threshold sweep
- `run_baseline_experiments(...)` — Exp 4: baseline pairs prediction
- `run_ablation_study(...)` — Exp 9: component ablation
- `run_oracle_batch_ordering(...)` — Exp 5: oracle vs random ordering
- `run_document_difficulty_training(...)` — Exp 1b: doc-level difficulty model
- `run_document_difficulty_evaluation(...)` — Exp 10: evaluate doc difficulty
- `get_predictor(mode, ...)` → `IterativeTLinkExtractor` or `BatchTLinkPredictor`
- `get_safe_model_name(model_label)` → filesystem-safe string
- `save_pickle(data, filepath)` — saves pickle with parent dir creation
- `load_nt_types_from_jsonl(path)` — loads NarrativeTime event type annotations

### `data/construct_datasets.py`
- `parse_timebank_tml(file_path)` → `TimebankMetadata`
- `load_all_timebank_metadata(dir)` → Dict[name, metadata]
- `enrich_document_with_metadata(doc, metadata)` → enriched Document
- Builds all 8 dataset pkl files

---

## Common Commands

All Python commands must be run from the local virtual environment. Always activate it first:

```bash
# Activate virtual environment (Windows) — do this before any python command
.venv\Scripts\activate

# Install / sync dependencies
uv sync

# Rebuild all datasets from raw sources
.venv\Scripts\python data/construct_datasets.py

# experiments_dashboard — development server
cd experiments_dashboard && npm run dev

# experiments_dashboard — sync data from results/
.venv\Scripts\python experiments_dashboard/sync_experiments_data.py
```

---

## Data Loading

Always use `load_dataset()` — handles backward-compatible pickle loading:

```python
from tre.utils.data_utils import load_dataset, split_dataset

docs = load_dataset()  # default: data/datasets/timebankNT_start_point.pkl
splits = split_dataset(docs, val_size=10)
# splits["val"]        → 10 large docs (training/validation)
# splits["big_test"]   → 4 large docs (evaluation)
# splits["small_test"] → 19 small docs (main experiments)
# splits["excluded"]   → 3 problematic/oversized docs
```

---

## Known Issues

- `TlinkClosure` doesn't populate initial confidence scores for gold TLinks; `None` confidence propagates as 0 in closure chains.
- Raw scores (0-100) vs probabilities (0-1) scale inconsistency in some calibration paths.

---

<!-- OPENSPEC:START -->
## OpenSpec Instructions

Always open `@/openspec/AGENTS.md` when the request:
- Mentions planning or proposals (words like proposal, spec, change, plan)
- Introduces new capabilities, breaking changes, architecture shifts, or big performance/security work
- Sounds ambiguous and you need the authoritative spec before coding

Use `@/openspec/AGENTS.md` to learn:
- How to create and apply change proposals
- Spec format and conventions
- Project structure and guidelines

Keep this managed block so 'openspec update' can refresh the instructions.
<!-- OPENSPEC:END -->
