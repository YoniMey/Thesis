# Project Context

## Purpose
Temporal Relation Extraction (TRE) research system for extracting and analyzing temporal relationships (TLinks) between events and time expressions using Large Language Models through the DSPy framework. The system processes TimeML-format documents and evaluates temporal relation classification for NLP research.

**Goals:**
- Extract temporal relations from text using LLM-based approaches
- Apply transitive closure reasoning to infer additional relations
- Evaluate and compare model performance on temporal reasoning tasks
- Provide confidence calibration for model predictions
- Visualize results through an interactive dashboard

## Tech Stack

### Python Backend (Core)
- **Python 3.11+** - Primary language
- **DSPy** - LLM orchestration framework for structured prompting
- **tieval** - Temporal information evaluation framework
- **NumPy/Pandas** - Data manipulation and analysis
- **Plotly** - Interactive visualization and calibration dashboards
- **lxml** - TimeML XML parsing
- **MLflow** - Experiment tracking (optional)

### Dashboard (Frontend)
- **React 18** - UI framework
- **Vite** - Build tool and dev server
- **Tailwind CSS** - Styling
- **Recharts** - Data visualization
- **Lucide React** - Icons

### Package Management
- **uv** - Python package manager (preferred)
- **npm** - Node.js package manager for dashboard

## Project Conventions

### Code Style
- **Classes**: PascalCase (e.g., `Document`, `TlinkClosure`, `EventInstance`)
- **Functions/methods**: snake_case (e.g., `get_marked_text`, `create_closure`)
- **Constants**: UPPER_SNAKE_CASE (e.g., `Relations.BEFORE`)
- **Private methods**: Prefix with underscore (e.g., `_modify_tlinks`, `_identify_isolated_entities`)
- **Type hints**: Use typing module for all function signatures
- **Docstrings**: Use triple-quoted docstrings with Args/Returns sections for public methods

### Architecture Patterns
- **Data classes**: Use `@dataclass` for simple data containers (e.g., `EventInstance`)
- **Entity hierarchy**: Base `Entity` class with `Event`, `Timex`, `Signal` subclasses
- **Adapter pattern**: Support both native objects and tieval library objects via constructor parameters
- **Serialization**: `to_dict()` methods for JSON serialization, pickle for complex objects

### File Organization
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
│   ├── experiments_utils.py
│   └── README.md
├── scripts/                    # One-off maintenance scripts
│   ├── convert_isolation_to_new_format.py
│   ├── recompute_all_metrics.py
│   └── topological_analysis.py
├── data/                       # All data files
│   ├── TimebankNT/             # Primary dataset
│   ├── narrative_time/         # Narrative time utilities
│   └── guidelines/             # Guideline text files
├── results/                    # Experiment results
├── dashboard/                  # React visualization dashboard
├── docs/                       # Documentation
├── config/                     # Configuration files
│   └── models_settings.json
├── openspec/                   # Project specifications
├── pyproject.toml
└── CLAUDE.md
```

### Testing Strategy
- Experiments run via Jupyter notebooks (`run_experiments.ipynb`)
- Results serialized to JSON + pickle for reproducibility
- Evaluation against gold-standard TimeML annotations
- Metrics: confusion matrices, per-relation F1, accuracy

### Git Workflow
- Feature branches for new experiments or capabilities
- Commit messages should describe the change purpose
- Keep experiment results in `results/` directory

## Domain Context

### TimeML Entities
- **Event**: An occurrence or state mentioned in text (has class, tense, aspect)
- **Timex**: A temporal expression (DATE, TIME, DURATION, SET) with normalized value
- **EventInstance**: A specific instantiation of an Event with grammatical attributes
- **Signal**: A word indicating temporal relationship (e.g., "before", "after", "during")
- **TLink**: A temporal link connecting two entities with a relation type

### Temporal Relations
The system uses Allen's interval algebra relations:
- `BEFORE` / `AFTER` - Strict precedence
- `INCLUDES` / `IS_INCLUDED` - Containment
- `SIMULTANEOUS` - Co-occurrence
- `UNKNOWN` - Undetermined relation

### Prediction Modes
1. **Closure mode**: Iteratively predict relations + apply transitive closure inference
2. **Pairs mode**: Direct pairwise prediction without closure
3. **Start-point mode**: Focus on event onset times (excludes containment relations)

### Transitive Closure
Relations can be inferred through chains: if A BEFORE B and B BEFORE C, then A BEFORE C. The `TlinkClosure` class computes the full closure with confidence propagation (minimum confidence along inference chains).

## Important Constraints

- **API Rate Limits**: LLM APIs (OpenRouter, Gemini) have rate limits; batch predictions accordingly
- **Memory**: Large documents with many entities create O(n²) entity pairs
- **Confidence Scale**: Some paths use 0-100 raw scores, others use 0-1 probabilities (known issue)
- **Gold TLink Confidence**: Initial gold TLinks don't always have confidence scores populated

## External Dependencies

### LLM APIs
- **OpenRouter API** - Access to various models (Gemini, DeepSeek, Qwen, etc.)
- **Google Gemini API** - Direct access to Gemini models
- API keys loaded from environment variables

### Configuration
- `models_settings.json` - Model configurations and API endpoints

### Data Sources
- **TimebankNT** - Primary evaluation corpus (`data/TimebankNT/`)
- TimeML XML format documents with gold-standard annotations
