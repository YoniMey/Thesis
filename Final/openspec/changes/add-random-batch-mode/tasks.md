## 1. Implementation

- [x] 1.1 Add `"random"` to the `Literal` type hint in `TlinkClosure.get_next_batch()` `mode` parameter (`src/tre/domain/tlink_closure.py`)
- [x] 1.2 Implement the `elif mode == "random":` branch in `get_next_batch()`: randomly sample `min(batch_size, len(unlabeled_pairs))` pairs using `random.sample()` with a seeded RNG, normalize each to text order via `_normalize_pair_order()`, and discard symmetric counterparts from `unlabeled_pairs`
- [x] 1.3 Add an optional `seed: int = 42` parameter to `get_next_batch()` for reproducibility (used only by random mode)
- [x] 1.4 Update `Literal` type hint in `IterativeTLinkExtractor.__init__()` (`src/tre/extraction/dspy_tlinks.py`) to include `"random"`
- [x] 1.5 Update `Literal` type hint in `get_predictor()` (`experiments/experiments_utils.py`) to include `"random"`
- [x] 1.6 Update `Literal` type hint in `run_tlinks_extraction()` (`experiments/experiments_utils.py`) to include `"random"`

## 2. Verification
- [ ] 2.1 Manually test random mode produces different batches than other modes but is deterministic with same seed
