# Design: Project Reorganization

## Context
The current project is a research codebase for Temporal Relation Extraction that has grown organically. All 14+ core Python modules sit at the root level, making it difficult to:
- Understand module dependencies at a glance
- Package and distribute the code
- Maintain clear boundaries between components
- Onboard new contributors

The project uses `pyproject.toml` with package name "restart-again" and uses uv for dependency management.

## Goals / Non-Goals

**Goals:**
- Establish a clean `src/` layout with proper Python package structure
- Separate domain objects, extraction system, experiments, and utilities into dedicated directories
- Consolidate duplicate directories (results, dashboards)
- Improve code discoverability and maintainability
- Enable proper `pip install -e .` development workflow

**Non-Goals:**
- Refactoring internal code logic (only moving files and updating imports)
- Changing the DSPy or LLM integration patterns
- Modifying the dashboard architecture
- Changing the data storage format

## Decisions

### Decision: Directory Layout
Use a standard Python project layout with `src/` directory, organized by conceptual layers:

```
project-root/
├── src/
│   └── tre/                        # Main Python package
│       ├── __init__.py
│       ├── domain/                 # Domain objects layer
│       │   ├── __init__.py
│       │   ├── entities.py         # Entity, Event, Timex, Signal, TLink
│       │   ├── document.py         # Document class
│       │   ├── parser.py           # TimeML parsing
│       │   └── temporal_relations.py  # Relation algebra
│       ├── extraction/             # TRE extraction layer
│       │   ├── __init__.py
│       │   ├── tlink_closure.py    # Transitive closure computation
│       │   ├── dspy_tlinks.py      # DSPy LLM extractors/predictors
│       │   └── results.py          # DocumentResult, ExperimentResults
│       ├── calibration/            # Confidence calibration
│       │   ├── __init__.py
│       │   └── isotonic.py
│       └── utils/                  # Shared utilities (importable)
│           ├── __init__.py
│           ├── data_utils.py       # Data processing helpers
│           └── openrouter_client.py # OpenRouter API client
├── experiments/                    # Experiment notebooks & orchestration
│   ├── run_experiments.ipynb
│   └── experiments_utils.py
├── scripts/                        # One-off maintenance scripts
│   ├── convert_isolation_to_new_format.py
│   ├── recompute_all_metrics.py
│   └── topological_analysis.py
├── data/                           # All data files
│   ├── TimebankNT/                 # Primary dataset
│   ├── narrative_time/             # Narrative time utilities
│   └── guidelines/                 # Guideline text files
├── results/                        # Experiment results (single location)
├── dashboard/                      # React dashboard (from dashboard_new/)
├── docs/                           # Documentation
├── openspec/                       # Specifications
├── config/                         # Configuration files
│   └── models_settings.json
├── pyproject.toml
└── CLAUDE.md
```

- **Rationale**: Clear separation between domain representation (what we work with), extraction logic (how we extract/evaluate), and experiments (how we run and analyze)

### Decision: Layer Organization

**Domain Layer (`src/tre/domain/`)** - TimeML data structures and parsing:
- `entities.py` - Entity, Event, Timex, Signal, EventInstance, TLink
- `document.py` - Document class (loads/represents TimeML documents)
- `parser.py` - TimeML XML parsing utilities
- `temporal_relations.py` - Relation algebra (bitflags, composition, inversion)

- **Rationale**: These define the data model; they're imported by the extraction layer but don't depend on it

**Extraction Layer (`src/tre/extraction/`)** - TRE extraction and evaluation:
- `tlink_closure.py` - TlinkClosure class, transitive closure computation
- `dspy_tlinks.py` - IterativeTLinkExtractor, BatchTLinkPredictor, DSPy config
- `results.py` - DocumentResult, ExperimentResults, metrics computation

- **Rationale**: These implement the TRE logic; they depend on the domain layer and utils

**Calibration (`src/tre/calibration/`)** - Confidence calibration:
- `isotonic.py` - Isotonic regression calibration

- **Rationale**: Separate concern, optional post-processing; could be extended with other calibration methods

**Utils (`src/tre/utils/`)** - Shared utilities imported by other modules:
- `data_utils.py` - Data processing helpers (imported by experiments_utils, topological_analysis)
- `openrouter_client.py` - OpenRouter API client (imported by dspy_tlinks)

- **Rationale**: These are shared utilities that need to be importable via `from tre.utils import ...`

**Experiments (`experiments/`)** - Running and orchestrating experiments:
- `run_experiments.ipynb` - Main experiment notebook
- `experiments_utils.py` - Experiment orchestration functions

- **Rationale**: Not part of the installed package; these are execution entry points that use the tre package

**Scripts (`scripts/`)** - One-off maintenance scripts:
- `convert_isolation_to_new_format.py`
- `recompute_all_metrics.py`
- `topological_analysis.py`

- **Rationale**: Standalone scripts that are run occasionally, not imported by core modules

### Decision: Package Name
Keep `tre` (Temporal Relation Extraction) as the package name within `src/`.
- **Rationale**: Short, descriptive, follows Python naming conventions

### Decision: Dashboard Consolidation
Keep `dashboard_new/` as the sole dashboard, rename to `dashboard/`.
- **Rationale**: User preference to keep the new dashboard
- **Action**: Remove old `dashboard/` after verifying new dashboard works

### Decision: Results Consolidation
Keep single `results/` directory, archive/remove legacy result directories.
- Directories to remove: `results_old/`, `results2/`, `results_old_20260107_151336/`
- **Rationale**: Single source of truth for results
- **Action**: Verify no critical data before deletion

### Decision: File Naming Convention
Convert to lowercase snake_case for all module files:
- `Document.py` → `document.py`
- `Results.py` → `results.py`
- `DSPy_tlinks.py` → `dspy_tlinks.py`

- **Rationale**: Follows PEP 8 conventions, consistent with Python standards

## Risks / Trade-offs

| Risk | Impact | Mitigation |
|------|--------|------------|
| Breaking existing notebooks | High | Update imports in all notebooks |
| Losing data in results cleanup | Medium | Verify contents before deletion |
| Circular imports between layers | Medium | Clear layer dependencies: domain → extraction → experiments |
| Path references to data/config | Medium | Update all hardcoded paths |

## Migration Plan

### Phase 1: Create Structure
1. Create `src/tre/domain/`, `src/tre/extraction/`, `src/tre/utils/` sub-packages
2. Create `experiments/`, `scripts/`, `docs/` directories
3. Copy (not move) modules to new locations
4. Update internal imports in copied files
5. Create `__init__.py` files with exports

### Phase 2: Update References
1. Update experiment notebooks
2. Update utility scripts
3. Update dashboard Python scripts
4. Update `pyproject.toml`

### Phase 3: Consolidate
1. Rename `dashboard_new/` to `dashboard/`, remove old
2. Verify and archive old results directories
3. Move guideline files to `data/guidelines/`

### Phase 4: Clean Up
1. Remove original root-level Python modules
2. Delete archived/duplicate directories
3. Update documentation

### Rollback
If issues discovered:
1. Keep original root-level modules
2. Restore from git history
3. Revert `pyproject.toml` changes

## Resolved Questions
- **`models_settings.json`**: Move to `config/` directory
- **`data/narrative_time/`**: Keep outside `src/` for now - only two functions are used, needs further consideration on how to integrate correctly
- **`results_old/` directories**: No data needs to be preserved, safe to delete
