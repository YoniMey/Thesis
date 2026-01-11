# Implementation Tasks

## 1. Create Directory Structure
- [x] 1.1 Create `src/tre/` root package directory with `__init__.py`
- [x] 1.2 Create `src/tre/domain/` sub-package for domain objects
- [x] 1.3 Create `src/tre/extraction/` sub-package for TRE extraction system
- [x] 1.4 Create `src/tre/calibration/` sub-package for confidence calibration
- [x] 1.5 Create `src/tre/utils/` sub-package for shared utilities
- [x] 1.6 Create `experiments/` directory for notebooks and experiment scripts
- [x] 1.7 Create `scripts/` directory for one-off scripts
- [x] 1.8 Create `docs/` directory for documentation

## 2. Organize Data Directory
- [x] 2.1 Keep `data/TimebankNT/` as-is
- [x] 2.2 Create `data/guidelines/` and move guideline files there
- [x] 2.3 Keep `data/narrative_time/` package as-is

## 3. Move Domain Layer to `src/tre/domain/`
- [x] 3.1 Move `entities.py` to `src/tre/domain/entities.py`
- [x] 3.2 Move `Document.py` to `src/tre/domain/document.py`
- [x] 3.3 Move `parser.py` to `src/tre/domain/parser.py`
- [x] 3.4 Move `temporal_relations.py` to `src/tre/domain/temporal_relations.py`
- [x] 3.5 Create `src/tre/domain/__init__.py` with exports

## 4. Move Extraction Layer to `src/tre/extraction/`
- [x] 4.1 Move `tlink_closure.py` to `src/tre/extraction/tlink_closure.py`
- [x] 4.2 Move `DSPy_tlinks.py` to `src/tre/extraction/dspy_tlinks.py`
- [x] 4.3 Move `Results.py` to `src/tre/extraction/results.py`
- [x] 4.4 Create `src/tre/extraction/__init__.py` with exports

## 5. Move Calibration to `src/tre/calibration/`
- [x] 5.1 Move `isotonic_calibration.py` to `src/tre/calibration/isotonic.py`
- [x] 5.2 Create `src/tre/calibration/__init__.py` with exports

## 6. Move Utils to `src/tre/utils/`
- [x] 6.1 Move `data_utils.py` to `src/tre/utils/data_utils.py`
- [x] 6.2 Move `openrouter_client.py` to `src/tre/utils/openrouter_client.py`
- [x] 6.3 Create `src/tre/utils/__init__.py` with exports

## 7. Move Experiments
- [x] 7.1 Move `run_experiments.ipynb` to `experiments/`
- [x] 7.2 Move `experiments_utils.py` to `experiments/`
- [x] 7.3 Create `experiments/README.md` with usage instructions

## 8. Move Scripts
- [x] 8.1 Move `convert_isolation_to_new_format.py` to `scripts/`
- [x] 8.2 Move `recompute_all_metrics.py` to `scripts/`
- [x] 8.3 Move `topological_analysis.py` to `scripts/`

## 9. Consolidate Dashboards
- [x] 9.1 Backup old `dashboard/` directory
- [x] 9.2 Remove old `dashboard/` directory
- [x] 9.3 Rename `dashboard_new/` to `dashboard/`
- [ ] 9.4 Update dashboard Python scripts paths if needed

## 10. Clean Up Results
- [x] 10.1 Keep `results/` as the primary results directory
- [x] 10.2 Delete `results_old/`
- [x] 10.3 Delete `results2/`
- [x] 10.4 Delete `results_old_20260107_151336/`

## 11. Create Package Exports
- [x] 11.1 Create `src/tre/__init__.py` with main public API
- [x] 11.2 Export key classes from domain layer in `src/tre/domain/__init__.py`
- [x] 11.3 Export key classes from extraction layer in `src/tre/extraction/__init__.py`
- [x] 11.4 Export calibration utilities in `src/tre/calibration/__init__.py`
- [x] 11.5 Export utils in `src/tre/utils/__init__.py`

## 12. Update Imports
- [x] 12.1 Update internal imports within domain layer modules
- [x] 12.2 Update internal imports within extraction layer modules (e.g., `from tre.utils.openrouter_client import ...`)
- [ ] 12.3 Update imports in experiment notebooks
- [x] 12.4 Update imports in experiments_utils.py
- [x] 12.5 Update imports in scripts
- [x] 12.6 Update dashboard Python scripts imports

## 13. Update Configuration
- [x] 13.1 Update `pyproject.toml` to use `src/` layout
- [x] 13.2 Create `config/` directory and move `models_settings.json` there
- [x] 13.3 Update paths in code that reference config/guideline files

## 14. Documentation
- [x] 14.1 Move existing documentation to `docs/`
- [x] 14.2 Update `CLAUDE.md` with new structure
- [x] 14.3 Update `openspec/project.md` with new file organization
- [x] 14.4 Create `docs/README.md` with project overview

## 15. Validation
- [ ] 15.1 Run `uv sync` / `pip install -e .` to verify installation
- [ ] 15.2 Test imports: `from tre.domain import Document, Entity, TLink`
- [ ] 15.3 Test imports: `from tre.extraction import TlinkClosure, DocumentResult`
- [ ] 15.4 Test imports: `from tre.utils import data_utils, OpenRouterClient`
- [ ] 15.5 Run experiment notebooks to verify they work
- [ ] 15.6 Verify dashboard scripts still function
