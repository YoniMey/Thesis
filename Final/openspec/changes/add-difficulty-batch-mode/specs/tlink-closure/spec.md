## ADDED Requirements

### Requirement: Difficulty Batch Selection Mode

The `TlinkClosure.get_next_batch()` method SHALL support `mode="difficulty"` to select entity pairs in order of predicted difficulty (easiest pairs first).

- The method SHALL accept an optional `difficulty_scores` parameter: a `Dict[tuple[int,int], float]` mapping entity index pairs to difficulty scores in [0.0, 1.0] (0=easy, 1=hard)
- When `mode="difficulty"`, `difficulty_scores` MUST be provided or a ValueError SHALL be raised
- On the first call with difficulty_scores, the method SHALL sort all pairs by score ascending and store the sorted list as `self._difficulty_sorted_pairs`
- Each subsequent call SHALL walk the stored sorted list, skip pairs no longer in `self.unlabeled_pairs`, and collect the first `batch_size` valid pairs
- When a pair is selected, its symmetric counterpart SHALL be tracked in a seen-set so it is skipped when encountered later in the sorted list
- The sorted list SHALL NOT use an advancing pointer because `_update_all_tlinks()` rebuilds `unlabeled_pairs` from scratch and inferred pairs can reappear after contradiction resolution
- Selected pairs SHALL be normalized to text order via `_normalize_pair_order()` (same as other modes)

#### Scenario: Difficulty mode selects easiest pairs first

- **GIVEN** entity pairs with difficulty scores: (e1,e2)=0.1, (e1,e3)=0.8, (e2,e3)=0.3
- **WHEN** `get_next_batch(mode="difficulty", batch_size=2, difficulty_scores=scores)` is called
- **THEN** the batch SHALL contain (e1,e2) and (e2,e3), the two easiest pairs

#### Scenario: Difficulty mode requires scores

- **WHEN** `get_next_batch(mode="difficulty")` is called without `difficulty_scores`
- **THEN** a ValueError SHALL be raised

#### Scenario: Sorted list persists across calls

- **GIVEN** a TlinkClosure with `_difficulty_sorted_pairs` already stored from a previous call
- **WHEN** `get_next_batch(mode="difficulty", difficulty_scores=scores)` is called again
- **THEN** the method SHALL reuse the stored sorted list, not re-sort

#### Scenario: Pairs resolved by closure are skipped

- **GIVEN** a stored sorted list with pair (e1,e2) at position 5
- **AND** (e1,e2) was resolved by transitive closure and is no longer in `self.unlabeled_pairs`
- **WHEN** `get_next_batch(mode="difficulty")` walks the sorted list
- **THEN** (e1,e2) SHALL be skipped

#### Scenario: Symmetric pairs are deduplicated

- **GIVEN** the sorted list contains both (e1,e2) at position 3 and (e2,e1) at position 7
- **WHEN** (e1,e2) is selected for the batch
- **THEN** (e2,e1) SHALL be skipped when encountered at position 7

## MODIFIED Requirements

### Requirement: Batch Selection Mode Parameter

The `TlinkClosure.get_next_batch()` method SHALL accept a `mode` parameter to control the batch selection strategy.

- `mode="connectivity"` (default): Prioritize pairs where entities have high graph connectivity (existing behavior)
- `mode="proximity"`: Prioritize pairs where entities are closest in the text
- `mode="difficulty"`: Prioritize pairs with lowest predicted difficulty score (easiest first)
- Any unrecognized mode SHALL raise a ValueError

#### Scenario: Default mode is connectivity

- **WHEN** `get_next_batch()` is called without a `mode` parameter
- **THEN** the method SHALL use connectivity-based selection (existing behavior)

#### Scenario: Explicit connectivity mode

- **WHEN** `get_next_batch(mode="connectivity")` is called
- **THEN** the method SHALL prioritize pairs based on sum of node degrees in the relation graph

#### Scenario: Unknown mode raises error

- **WHEN** `get_next_batch(mode="unknown_mode")` is called
- **THEN** a ValueError SHALL be raised
