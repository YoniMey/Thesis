# Tasks

## 1. TlinkClosure Implementation

- [x] 1.1 Add `mode` parameter to `get_next_batch()` with type `Literal["connectivity", "proximity"]` and default `"connectivity"`
- [x] 1.2 Implement helper method `_get_text_position(entity)` to extract start offset handling both `Entity` and `EventInstance`
- [x] 1.3 Add `_normalize_pair_order(i, j)` helper to ensure consistent text-order (lower offset first)
- [x] 1.4 Implement proximity scoring logic: `score = -abs(offset_i - offset_j)` (negative so smaller distance = higher score)
- [x] 1.5 Integrate text-order normalization into batch selection (applies to both modes)
- [x] 1.6 Update docstring for `get_next_batch()` explaining the two modes

## 2. DSPy Integration

- [x] 2.1 Add `batch_mode` parameter to `IterativeTLinkExtractor.__init__()` with default `"connectivity"`
- [x] 2.2 Store `batch_mode` as instance attribute
- [x] 2.3 Pass `mode=self.batch_mode` to `tlinks_closure.get_next_batch()` call in `forward()`

## 3. Testing

- [x] 3.1 Test proximity mode returns pairs sorted by text distance
- [x] 3.2 Test text-order normalization always returns (earlier, later) pairs
- [x] 3.3 Test connectivity mode still works as before (regression test)
- [x] 3.4 Test edge case: entities with same offset (should be stable)
- [x] 3.5 Test IterativeTLinkExtractor with both modes
