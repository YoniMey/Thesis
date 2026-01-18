# Change: Add proximity-based batch mode and text-order pair normalization

## Why

When annotating temporal relations, pairs of entities that are closer together in the text are typically easier for annotators (both human and LLM) to evaluate because the context is more localized. Currently, `get_next_batch` only supports a graph-connectivity-based strategy that prioritizes high-degree nodes for maximum closure inference, but does not consider annotation difficulty.

Additionally, the current implementation does not enforce a consistent ordering for entity pairs. The pair `(e2, e1)` may be returned instead of `(e1, e2)` even when e1 appears before e2 in the text, which creates inconsistent annotation patterns.

## What Changes

1. **Add "proximity" batch selection mode**: A new mode for `get_next_batch` that prioritizes pairs where the two entities are closest in the text (based on character offsets), making annotation easier.

2. **Enforce text-order normalization**: In all batch modes, ensure the returned pair `(source, target)` always has the source appearing before the target in the text (i.e., `source.offsets[0] < target.offsets[0]`). The symmetric pair is discarded from the unlabeled set.

3. **Propagate mode to DSPy extractors**: Update `IterativeTLinkExtractor` to accept and pass through the `batch_mode` parameter when calling `get_next_batch`.

## Impact

- **Affected code**:
  - `src/tre/extraction/tlink_closure.py` - `TlinkClosure.get_next_batch()` method
  - `src/tre/extraction/dspy_tlinks.py` - `IterativeTLinkExtractor.forward()` method
- **Backward compatibility**: The default behavior remains unchanged (connectivity mode). New mode is opt-in via parameter.
- **No breaking changes**: Existing callers of `get_next_batch()` and `IterativeTLinkExtractor` continue to work as before.
