# Change: Add random batch mode to get_next_batch()

## Why
Experiment 8 (Ablation study, variant A) requires a "Random batching" mode as a control/baseline to measure the contribution of intelligent batch selection strategies (connectivity, proximity, difficulty). Without a random baseline, we cannot quantify the value added by these strategies.

## What Changes
- Add a `"random"` case to the `mode` parameter in `TlinkClosure.get_next_batch()`
- Implementation: randomly sample `batch_size` pairs from `unlabeled_pairs` using a seeded RNG for reproducibility
- Normalize selected pairs to text order (consistent with other modes)
- Update `Literal` type hints in `get_next_batch()`, `IterativeTLinkExtractor.__init__()`, `get_predictor()`, and `run_tlinks_extraction()` to include `"random"`

## Impact
- Affected specs: batch-selection (new capability spec)
- Affected code:
  - `src/tre/extraction/tlink_closure.py:608` — `TlinkClosure.get_next_batch()` (add new mode branch)
  - `src/tre/extraction/dspy_tlinks.py:192` — `IterativeTLinkExtractor.__init__()` (update Literal type)
  - `experiments/experiments_utils.py:78,116` — `get_predictor()` and `run_tlinks_extraction()` (update Literal types)
