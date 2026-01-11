## ADDED Requirements

### Requirement: Source Directory Layout
The system SHALL organize all Python source code within a `src/` directory following Python packaging best practices.

#### Scenario: Package installation
- **WHEN** a developer runs `pip install -e .` or `uv sync`
- **THEN** the `tre` package from `src/tre/` is installed and importable

#### Scenario: Import isolation
- **WHEN** running Python from the project root
- **THEN** imports resolve through the installed package, not direct file paths

### Requirement: Domain Layer Package
The `src/tre/domain/` sub-package SHALL contain all TimeML data structures and parsing utilities.

#### Scenario: Import domain objects
- **WHEN** a user imports from `tre.domain`
- **THEN** `Entity`, `Event`, `Timex`, `Signal`, `EventInstance`, `TLink`, `Document`, and `Relations` are available

#### Scenario: Domain layer contents
- **WHEN** listing files in `src/tre/domain/`
- **THEN** it contains `entities.py`, `document.py`, `parser.py`, and `temporal_relations.py`

#### Scenario: Domain layer independence
- **WHEN** importing `tre.domain` modules
- **THEN** they do not depend on `tre.extraction` modules (no circular dependency)

### Requirement: Extraction Layer Package
The `src/tre/extraction/` sub-package SHALL contain the TRE extraction logic, closure computation, and evaluation.

#### Scenario: Import extraction components
- **WHEN** a user imports from `tre.extraction`
- **THEN** `TlinkClosure`, `IterativeTLinkExtractor`, `BatchTLinkPredictor`, `DocumentResult`, and `ExperimentResults` are available

#### Scenario: Extraction layer contents
- **WHEN** listing files in `src/tre/extraction/`
- **THEN** it contains `tlink_closure.py`, `dspy_tlinks.py`, and `results.py`

#### Scenario: Extraction layer depends on domain and utils
- **WHEN** `tre.extraction` modules import dependencies
- **THEN** they may import from `tre.domain` and `tre.utils` but not vice versa

### Requirement: Calibration Package
The `src/tre/calibration/` sub-package SHALL contain confidence calibration utilities.

#### Scenario: Import calibration
- **WHEN** a user imports from `tre.calibration`
- **THEN** isotonic calibration utilities are available

### Requirement: Utils Package
The `src/tre/utils/` sub-package SHALL contain shared utilities imported by other modules.

#### Scenario: Import utils
- **WHEN** a user imports from `tre.utils`
- **THEN** `data_utils` and `OpenRouterClient` are available

#### Scenario: Utils contents
- **WHEN** listing files in `src/tre/utils/`
- **THEN** it contains `data_utils.py` and `openrouter_client.py`

### Requirement: Experiments Directory
All experiment notebooks and experiment orchestration code SHALL be located in an `experiments/` directory at project root.

#### Scenario: Running experiments
- **WHEN** a user wants to run experiments
- **THEN** they find `run_experiments.ipynb` in `experiments/`

#### Scenario: Experiment utilities
- **WHEN** experiment orchestration functions are needed
- **THEN** they find `experiments_utils.py` in `experiments/`

#### Scenario: Experiment documentation
- **WHEN** a user opens `experiments/`
- **THEN** a README explaining how to run experiments is available

### Requirement: Scripts Directory
One-off maintenance and analysis scripts SHALL be located in a `scripts/` directory at project root.

#### Scenario: Maintenance scripts
- **WHEN** running maintenance or conversion scripts
- **THEN** they are found in `scripts/`

#### Scenario: Scripts contents
- **WHEN** listing files in `scripts/`
- **THEN** it contains `convert_isolation_to_new_format.py`, `recompute_all_metrics.py`, and `topological_analysis.py`

### Requirement: Data Directory Organization
All data files SHALL be organized within a `data/` directory with clear subdirectories.

#### Scenario: Dataset location
- **WHEN** accessing the TimebankNT dataset
- **THEN** files are found in `data/TimebankNT/`

#### Scenario: Guidelines location
- **WHEN** accessing guideline text files
- **THEN** files are found in `data/guidelines/`

### Requirement: Documentation Directory
Project documentation SHALL be organized in a `docs/` directory.

#### Scenario: Documentation access
- **WHEN** a user looks for project documentation
- **THEN** documentation files are found in `docs/`

### Requirement: Single Results Directory
Experiment results SHALL be stored in a single `results/` directory at the project root.

#### Scenario: Results storage
- **WHEN** an experiment produces output
- **THEN** results are saved to `results/` subdirectories

#### Scenario: No duplicate results directories
- **WHEN** listing directories at project root
- **THEN** only one `results/` directory exists (no `results_old/`, `results2/`, etc.)

### Requirement: Single Dashboard Directory
The dashboard application SHALL be in a single `dashboard/` directory using the new dashboard implementation.

#### Scenario: Dashboard location
- **WHEN** a user wants to run the dashboard
- **THEN** they find it in `dashboard/`

#### Scenario: No duplicate dashboards
- **WHEN** listing directories at project root
- **THEN** only one `dashboard/` directory exists (no `dashboard_new/`)

### Requirement: Clean Project Root
The project root SHALL contain only essential configuration files and top-level directories.

#### Scenario: Root directory contents
- **WHEN** listing the project root
- **THEN** Python source code is in `src/`
- **AND** data is in `data/`
- **AND** experiments are in `experiments/`
- **AND** scripts are in `scripts/`
- **AND** documentation is in `docs/`
- **AND** results are in `results/`
- **AND** dashboard is in `dashboard/`
- **AND** specifications are in `openspec/`
- **AND** configuration is in `config/`
- **AND** build files (`pyproject.toml`, `CLAUDE.md`) are at root

#### Scenario: No scattered Python modules
- **WHEN** listing `.py` files at the project root
- **THEN** no Python modules exist directly at root level

### Requirement: File Naming Convention
All Python module files within packages SHALL use lowercase snake_case naming following PEP 8 conventions.

#### Scenario: Module file names
- **WHEN** listing files in any `src/tre/` sub-package
- **THEN** all `.py` files use lowercase snake_case names (e.g., `document.py`, `dspy_tlinks.py`, `results.py`)

### Requirement: Convenience Imports
The root `tre` package SHALL provide convenience imports for commonly used classes.

#### Scenario: Quick import for notebooks
- **WHEN** a user writes `from tre import Document, TLink, TlinkClosure`
- **THEN** all specified classes are imported without navigating sub-packages

#### Scenario: Full API discovery
- **WHEN** a user inspects `tre.__all__`
- **THEN** a list of all public exports is returned
