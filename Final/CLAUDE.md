<!-- OPENSPEC:START -->
# OpenSpec Instructions

These instructions are for AI assistants working in this project.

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

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Temporal Relation Extraction (TRE) research system for extracting and analyzing temporal relationships (TLinks) between events and time expressions using LLMs through the DSPy framework. The system processes TimeML-format documents and evaluates temporal relation classification.

## Project Structure

```
project-root/
├── src/tre/                    # Main Python package
│   ├── domain/                 # Domain objects layer
│   │   ├── entities.py         # Entity, Event, Timex, Signal, TLink
│   │   ├── document.py         # Document class
│   │   ├── parser.py           # TimeML parsing
│   │   └── temporal_relations.py  # Relation algebra
│   ├── extraction/             # TRE extraction layer
│   │   ├── tlink_closure.py    # Transitive closure computation
│   │   ├── dspy_tlinks.py      # DSPy LLM extractors/predictors
│   │   └── results.py          # DocumentResult, ExperimentResults
│   ├── calibration/            # Confidence calibration
│   │   └── isotonic.py
│   └── utils/                  # Shared utilities
│       ├── data_utils.py
│       └── openrouter_client.py
├── experiments/                # Experiment notebooks & orchestration
│   ├── run_experiments.ipynb
│   └── experiments_utils.py
├── scripts/                    # One-off maintenance scripts
├── data/                       # All data files
│   ├── TimebankNT/             # Primary dataset
│   ├── narrative_time/         # Narrative time utilities
│   └── guidelines/             # Guideline text files
├── results/                    # Experiment results
├── dashboard/                  # React visualization dashboard
├── docs/                       # Documentation
├── config/                     # Configuration files
│   └── models_settings.json
└── openspec/                   # Project specifications
```

## Common Commands

### Python Environment
```bash
# Activate virtual environment (Windows)
.venv\Scripts\activate

# Install dependencies
uv sync  # or pip install -e .
```

### Running Experiments
Experiments are primarily run through `experiments/run_experiments.ipynb` Jupyter notebook. Key experiment functions in `experiments/experiments_utils.py`:
- `run_tlinks_extraction()` - Closure-based temporal relation extraction
- `run_pairs_classification()` - Direct pairwise relation prediction
- `run_isotonic_calibration()` - Confidence calibration pipeline
- `run_isolation_experiment()` - Entity isolation detection

### Dashboard
```bash
cd dashboard
npm install
npm run dev      # Development server
npm run build    # Production build
npm run lint     # Run ESLint
```

Dashboard data generation:
```bash
python dashboard/sync_dashboard.py
```

## Architecture

### Core Data Flow
```
TimeML Document → tre.domain.document (parsing, entity extraction)
    → tre.extraction.dspy_tlinks (LLM prediction via DSPy)
    → tre.extraction.tlink_closure (transitive closure computation)
    → tre.extraction.results (metrics & evaluation)
```

### Key Modules

**tre.domain** - TimeML data structures and parsing:
- `entities.py` - Data structures: `Entity`, `Event`, `Timex`, `Signal`, `TLink`. Relations enum: BEFORE, AFTER, INCLUDES, IS_INCLUDED, SIMULTANEOUS, UNKNOWN.
- `document.py` - Main `Document` class. Loads from TimeML XML or tieval objects. Creates transitive closure, identifies isolated entities. Supports "closure" and "start_point" prediction modes.
- `temporal_relations.py` - Relation type algebra using bitflags. Handles relation composition, inversion, and union operations.
- `parser.py` - TimeML XML parsing utilities.

**tre.extraction** - TRE extraction and evaluation:
- `tlink_closure.py` - `TlinkClosure` class computes transitive closure with confidence propagation (minimum along chains). Tracks inference provenance via `Trace` objects.
- `dspy_tlinks.py` - LLM integration: `IterativeTLinkExtractor`, `BatchTLinkPredictor`, `configure_dspy_llm()`. Loads model config from `config/models_settings.json`.
- `results.py` - `DocumentResult` and `ExperimentResults` classes for metrics. Confusion matrices, per-relation F1, accuracy. Serialization to JSON/pickle.

**tre.calibration** - Post-hoc confidence calibration:
- `isotonic.py` - Isotonic regression calibration. Generates interactive Plotly dashboards with reliability diagrams.

**tre.utils** - Shared utilities:
- `data_utils.py` - Data processing helpers.
- `openrouter_client.py` - OpenRouter API client.

### Prediction Modes
1. **Closure mode**: Iteratively predicts relations and applies transitive closure inference
2. **Pairs mode**: Direct pairwise prediction without closure computation
3. **Start-point mode**: Focuses on event onset times (excludes containment relations)

### Model Configuration
Models defined in `config/models_settings.json`. Supports OpenRouter API (Gemini, DeepSeek, Qwen, etc.) and direct Gemini API. API keys loaded from environment variables.

## Data

- **Input**: TimeML XML documents in `data/TimebankNT/`
- **Parsed documents**: `data/TimebankNT/timebankNT_docs.pkl`
- **Results**: `results/` (JSON + pickle)
- **Guidelines**: `data/guidelines/` (tlinks, start_points, isolated_entity guidelines)

## Usage

### Importing the Package
```python
# Domain objects
from tre.domain import Document, Entity, Event, Timex, TLink, Relations

# Extraction and evaluation
from tre.extraction import TlinkClosure, DocumentResult, ExperimentResults
from tre.extraction import IterativeTLinkExtractor, BatchTLinkPredictor

# Calibration
from tre.calibration import IsotonicCalibrator

# Utilities
from tre.utils import data_utils, OpenRouterClient
```

## Known Issues

From `confidence_analysis_report.md`:
- TlinkClosure doesn't populate initial confidence scores for gold TLinks
- Gold TLinks with None confidence propagate as 0 in closure chains
- Raw scores (0-100) vs probabilities (0-1) scale inconsistency in some paths
