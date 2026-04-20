## ADDED Requirements

### Requirement: Random Batch Selection Mode
The system SHALL support a `"random"` batch selection mode in `TlinkClosure.get_next_batch()` that randomly samples entity pairs from the unlabeled pool.

The random mode SHALL:
- Accept a `seed` parameter for reproducible pair selection
- Sample `min(batch_size, len(unlabeled_pairs))` pairs uniformly at random from the unlabeled pool
- Normalize selected pairs to text order using `_normalize_pair_order()` (consistent with all other modes)
- Remove both `(i, j)` and `(j, i)` from `unlabeled_pairs` after selection to prevent duplicates
- Use Python's `random` module with explicit seed management so that the RNG state does not affect other code

#### Scenario: Random batch returns correct number of pairs
- **WHEN** `get_next_batch(batch_size=50, mode="random", seed=42)` is called with >= 50 unlabeled pairs
- **THEN** exactly 50 pairs are returned, all normalized to text order

#### Scenario: Random batch exhausts remaining pairs
- **WHEN** `get_next_batch(batch_size=50, mode="random")` is called with only 20 unlabeled pairs remaining
- **THEN** all 20 pairs are returned

#### Scenario: Deterministic with same seed
- **WHEN** `get_next_batch(mode="random", seed=42)` is called twice on identical state
- **THEN** both calls return the same set of pairs

### Requirement: Random Mode Type Propagation
The `"random"` option SHALL be included in the `Literal` type hints of all functions in the batch mode call chain: `get_next_batch()`, `IterativeTLinkExtractor.__init__()`, `get_predictor()`, and `run_tlinks_extraction()`.

#### Scenario: Random mode accepted end-to-end
- **WHEN** `run_tlinks_extraction(docs, batch_mode="random")` is called
- **THEN** the random mode propagates through `get_predictor()` → `IterativeTLinkExtractor` → `get_next_batch()` without error
