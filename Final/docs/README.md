# Temporal Relation Extraction (TRE) Research System

## Overview

This project implements a research system for Temporal Relation Extraction (TRE) using Large Language Models (LLMs) through the DSPy framework. The system processes TimeML-format documents and evaluates temporal relation classification for NLP research.

## Key Features

- **LLM-based Extraction**: Uses DSPy framework for structured prompting of temporal relation extraction
- **Transitive Closure Reasoning**: Infers additional relations through Allen's interval algebra
- **Confidence Calibration**: Post-hoc isotonic regression for confidence score calibration
- **Interactive Dashboard**: React-based visualization for experiment results analysis

## Quick Start

### Installation

```bash
# Clone the repository
cd project-root

# Create virtual environment and install dependencies
uv sync  # or pip install -e .

# Activate virtual environment (Windows)
.venv\Scripts\activate
```

### Running Experiments

Open `experiments/run_experiments.ipynb` in Jupyter and run the experiment cells.

Key functions in `experiments/experiments_utils.py`:
- `run_tlinks_extraction()` - Closure-based temporal relation extraction
- `run_pairs_classification()` - Direct pairwise relation prediction
- `run_isotonic_calibration()` - Confidence calibration pipeline
- `run_isolation_experiment()` - Entity isolation detection

### Dashboard

```bash
cd dashboard
npm install
npm run dev      # Development server at http://localhost:5173
```

## Package Usage

```python
# Import domain objects
from tre.domain import Document, Entity, Event, Timex, TLink, Relations

# Import extraction/evaluation
from tre.extraction import TlinkClosure, DocumentResult, ExperimentResults
from tre.extraction import IterativeTLinkExtractor, BatchTLinkPredictor

# Import calibration
from tre.calibration import IsotonicCalibrator

# Import utilities
from tre.utils import data_utils, OpenRouterClient
```

## Project Structure

```
project-root/
├── src/tre/                    # Main Python package
│   ├── domain/                 # Domain objects (entities, document, relations)
│   ├── extraction/             # TRE extraction and evaluation
│   ├── calibration/            # Confidence calibration
│   └── utils/                  # Shared utilities
├── experiments/                # Notebooks and experiment scripts
├── scripts/                    # One-off maintenance scripts
├── data/                       # Datasets and guidelines
│   ├── TimebankNT/             # Primary dataset
│   ├── narrative_time/         # Narrative time utilities
│   └── guidelines/             # Guideline text files
├── results/                    # Experiment results
├── dashboard/                  # React visualization app
├── docs/                       # Documentation
├── config/                     # Configuration files
└── openspec/                   # Project specifications
```

## Documentation

- [Dashboard Specification](dashboard-specification.md) - Full specification for the visualization dashboard
- [CLAUDE.md](../CLAUDE.md) - AI assistant guidance for working with the codebase
- [Experiments README](../experiments/README.md) - Guide to running experiments

## Domain Concepts

### TimeML Entities
- **Event**: An occurrence or state mentioned in text (has class, tense, aspect)
- **Timex**: A temporal expression (DATE, TIME, DURATION, SET) with normalized value
- **Signal**: A word indicating temporal relationship (e.g., "before", "after", "during")
- **TLink**: A temporal link connecting two entities with a relation type

### Temporal Relations (Allen's Interval Algebra)
- `BEFORE` / `AFTER` - Strict precedence
- `INCLUDES` / `IS_INCLUDED` - Containment
- `SIMULTANEOUS` - Co-occurrence
- `UNKNOWN` - Undetermined relation

### Prediction Modes
1. **Closure mode**: Iteratively predict relations + apply transitive closure inference
2. **Pairs mode**: Direct pairwise prediction without closure
3. **Start-point mode**: Focus on event onset times (excludes containment relations)

## Configuration

Model configurations are stored in `config/models_settings.json`. The system supports:
- OpenRouter API (Gemini, DeepSeek, Qwen, etc.)
- Direct Google Gemini API

API keys are loaded from environment variables.

## License

Research use only.
