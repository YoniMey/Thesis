# Change: Add difficulty-based batch mode for closure extraction

## Why
Phase 2 of the experiment plan (M3) requires comparing batch ordering strategies. An "easy-first" difficulty mode prioritizes pairs the model is likely to classify correctly, seeding the closure graph with reliable relations before tackling harder pairs. The difficulty model (`CombinedDifficultyModel`) is already trained and saved at `experiments/results/difficulty_scores/combined_model.pt`.

## What Changes
1. **Add "difficulty" batch selection mode** to `TlinkClosure.get_next_batch()` using a pre-sorted list (sort all pairs by predicted difficulty once, walk the list on each call to select the next batch of easy pairs)
2. **Add difficulty precomputation** in `IterativeTLinkExtractor.forward()` using the trained `CombinedDifficultyModel` — computes difficulty scores for all entity pairs once per document before the extraction loop begins
3. **Thread difficulty model parameters** through `experiments_utils.py` (`get_predictor()` and `run_tlinks_extraction()`)

## Impact
- Affected specs: `tlink-closure`, `dspy-tlinks`
- Affected code:
  - `src/tre/domain/tlink_closure.py` — `get_next_batch()` method
  - `src/tre/extraction/dspy_tlinks.py` — `IterativeTLinkExtractor` class
  - `experiments/experiments_utils.py` — `get_predictor()` and `run_tlinks_extraction()`
- Backward compatibility: Default mode remains "connectivity". New mode is opt-in via parameter.
- No breaking changes.
