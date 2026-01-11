# Change: Reorganize Project Structure

## Why
The current project has all core Python modules at the root level (14+ files), making it difficult to navigate, maintain, and package. A proper directory structure will improve code organization, separate concerns by conceptual layer (domain objects vs. extraction system vs. experiments), and establish a professional research project layout.

## What Changes
- **BREAKING**: Move all source code into `src/tre/` package with layered sub-packages:
  - `src/tre/domain/` - Domain objects (entities, document, parser, temporal_relations)
  - `src/tre/extraction/` - TRE extraction system (tlink_closure, dspy_tlinks, results)
  - `src/tre/calibration/` - Confidence calibration (isotonic)
  - `src/tre/utils/` - Shared utilities (data_utils, openrouter_client)
- Create `experiments/` directory for notebooks and experiment orchestration
- Create `scripts/` directory for one-off maintenance scripts
- Create `docs/` directory for documentation
- Create `data/guidelines/` for guideline text files
- Create `config/` directory and move `models_settings.json` there
- Consolidate results directories (keep `results/`, remove legacy duplicates)
- Keep `dashboard_new/` as `dashboard/`, remove old dashboard
- Clean up legacy/duplicate directories (`results_old/`, `results2/`, `results_old_20260107_151336/`)
- Update all import statements throughout the codebase
- Update `pyproject.toml` to reference new package structure

## Impact
- Affected specs: project-structure (new)
- Affected code: All Python modules, import statements, Jupyter notebooks
- Breaking: Import paths will change from `from Document import Document` to `from tre.domain import Document`
