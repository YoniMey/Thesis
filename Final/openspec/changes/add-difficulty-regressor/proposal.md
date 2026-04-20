# Change: Add Difficulty Regressor for Temporal Relation Prediction

## Why
Identifying parameters that influence the difficulty of predicting temporal relations is essential for improving model calibration, targeted training, and understanding failure modes. A regressor that quantifies difficulty enables prioritizing hard pairs for additional processing and better confidence estimation.

## What Changes
- **Data Construction (Prerequisite)**: Create unified dataset combining NarrativeTime annotations with Timebank Dense metadata
- Add a new `difficulty` module under `src/tre/difficulty/`
- Implement feature extraction functions for entity pairs (distance, typology, entity metadata, contextual features)
- Create ensemble-based difficulty labeling using multiple models and runs
- Train a scikit-learn regressor to predict difficulty from features
- Provide `get_pair_difficulty(entity_a, entity_b, context)` function for inference
- Add experiment utilities for difficulty analysis and correlation studies in `experiments/experiments_utils.py`

## Impact
- Affected specs: New `difficulty-regressor` capability
- Affected code:
  - `data/construct_combined_dataset.py` (new - combines NT and Timebank data)
  - `data/TimebankNT/timebankNT_combined.pkl` (new - enriched dataset)
  - `src/tre/difficulty/__init__.py` (new package)
  - `src/tre/difficulty/feature_extraction.py` (new - entity pair feature extraction)
  - `src/tre/difficulty/difficulty_scorer.py` (new - ensemble-based difficulty scoring)
  - `src/tre/difficulty/difficulty_regressor.py` (new - regressor training and inference)
  - `experiments/experiments_utils.py` (add `run_difficulty_experiment` function)
  - `experiments/run_experiments.ipynb` (add difficulty analysis section)
