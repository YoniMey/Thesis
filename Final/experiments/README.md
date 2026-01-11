# Experiments

This directory contains experiment notebooks and orchestration utilities.

## Files

- `run_experiments.ipynb` - Main Jupyter notebook for running TRE experiments
- `experiments_utils.py` - Utility functions for experiment orchestration

## Usage

1. Activate the virtual environment:
   ```bash
   # Windows
   .venv\Scripts\activate
   ```

2. Open and run `run_experiments.ipynb` in Jupyter

## Key Functions in experiments_utils.py

- `run_tlinks_extraction()` - Closure-based temporal relation extraction
- `run_pairs_classification()` - Direct pairwise relation prediction
- `run_isotonic_calibration()` - Confidence calibration pipeline
- `run_isolation_experiment()` - Entity isolation detection
