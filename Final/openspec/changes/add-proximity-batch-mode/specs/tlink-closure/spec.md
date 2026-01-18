## ADDED Requirements

### Requirement: Proximity Batch Selection Mode

The `TlinkClosure.get_next_batch()` method SHALL support a `mode` parameter that accepts `"proximity"` to select entity pairs based on text proximity.

When `mode="proximity"`:
- The method SHALL prioritize pairs where the two entities have the smallest character offset distance
- Distance SHALL be calculated as `abs(entity1.offsets[0] - entity2.offsets[0])`
- For entities with equal distances, selection order is implementation-defined

#### Scenario: Proximity mode selects closest pairs first

- **GIVEN** a document with entities at offsets: e1=(10,15), e2=(20,25), e3=(100,105)
- **WHEN** `get_next_batch(mode="proximity", batch_size=2)` is called
- **THEN** the batch SHALL contain the pair (e1,e2) with distance 10, prioritized over pairs with larger distances

#### Scenario: Proximity mode with EventInstance entities

- **GIVEN** entities where some are `EventInstance` objects (which reference parent `Event` with offsets)
- **WHEN** `get_next_batch(mode="proximity")` is called
- **THEN** the method SHALL use the parent Event's offsets for distance calculation

### Requirement: Text-Order Pair Normalization

The `TlinkClosure.get_next_batch()` method SHALL return entity pairs in text order, where the first entity in each pair appears earlier in the document than the second.

- For each pair `(source, target)` returned, `source.offsets[0]` SHALL be less than or equal to `target.offsets[0]`
- The symmetric pair SHALL be removed from the unlabeled pairs set
- This normalization SHALL apply to all batch selection modes

#### Scenario: Pairs returned in text order

- **GIVEN** unlabeled pairs including both (e1, e2) and (e2, e1) where e1 appears at offset 10 and e2 at offset 50
- **WHEN** `get_next_batch()` is called with any mode
- **THEN** only (e1, e2) SHALL be included in results, never (e2, e1)

#### Scenario: Symmetric pair removal

- **GIVEN** unlabeled pairs set containing (e1, e2) and (e2, e1)
- **WHEN** a pair is selected for the batch
- **THEN** both (e1, e2) and (e2, e1) SHALL be removed from the unlabeled pairs set

### Requirement: Batch Selection Mode Parameter

The `TlinkClosure.get_next_batch()` method SHALL accept a `mode` parameter to control the batch selection strategy.

- `mode="connectivity"` (default): Prioritize pairs where entities have high graph connectivity (existing behavior)
- `mode="proximity"`: Prioritize pairs where entities are closest in the text

#### Scenario: Default mode is connectivity

- **WHEN** `get_next_batch()` is called without a `mode` parameter
- **THEN** the method SHALL use connectivity-based selection (existing behavior)

#### Scenario: Explicit connectivity mode

- **WHEN** `get_next_batch(mode="connectivity")` is called
- **THEN** the method SHALL prioritize pairs based on sum of node degrees in the relation graph
