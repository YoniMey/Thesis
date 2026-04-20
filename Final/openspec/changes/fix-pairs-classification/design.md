## Context

`run_pairs_classification()` predicts temporal relations for all entity pairs in a document using batch-by-batch LLM calls, without iterative closure. Experiment 5 requires two variants:

- **Exp 5a**: Predict all pairs, count contradictions in raw predictions (no resolution), report metrics.
- **Exp 5b**: Predict all pairs, apply post-hoc closure with conflict resolution, report metrics before AND after resolution. The specific resolution method is TBD (depends on Experiment 4 results).

The key design question (raised in `docs/future_changes.md`): where should the contradiction counting, closure, and conflict resolution logic live, given that they operate on fully-predicted document-level results?

## Goals / Non-Goals

- **Goals:**
  - Fix all 5 identified bugs in `run_pairs_classification` and `get_predictor`.
  - Always detect contradictions by building closure from document predictions.
  - When `solve_contradictions=True`, save both pre-closure and post-closure `ExperimentResults`.
  - Track corrected/inferred TLinks in the post-closure results.

- **Non-Goals:**
  - Extending `BatchTLinkPredictor._solve_contradictions()` to document level (it operates on batch-level pairs, different use case).
  - Implementing new conflict resolution strategies (that's change #4 in future_changes.md). We accept a `conflict_resolution` parameter but only `"ilp"` is implemented until Experiment 4 determines the best method.
  - Modifying `TlinkClosure` internals.
  - Modifying `create_batch_examples` to accept `start_point` (we load guidelines explicitly instead).

## Decisions

### 1. Post-hoc closure logic lives inline in `run_pairs_classification`

**Decision:** Add the post-hoc closure logic directly inside `run_pairs_classification()`, after the per-batch prediction loop completes for each document.

**Rationale:**
- The logic is experiment-specific, not a reusable prediction component.
- Follows the same pattern as `run_tlinks_extraction`, which has its closure logic inline via `IterativeTLinkExtractor`.
- Avoids premature abstraction — can be extracted into a utility if it's reused later.

### 2. Always build closure for contradiction detection

**Decision:** For EVERY document (regardless of `solve_contradictions`), after collecting all predictions:
1. Build a `TlinkClosure` from the document's entities and predicted TLinks.
2. Call `reset_contradiction(mode="before")` → `update_tlinks(predictions)` → `reset_contradiction(mode="after")`.
3. Read `len(closure.contradiction_pairs)` to get the actual number of contradictory matrix pairs.
4. Store in `doc_result.num_contradictions`.

**Note on contradiction counting:** `contradiction_pairs` counts matrix cells `(i,j)` where the relation is `Relations.CONTRADICTION` — these are the actual contradictions. `possible_contradiction_tlinks` is different: it maps *added TLinks* involved in those contradictions (candidates for ILP correction). The existing `run_tlinks_extraction` pipeline stores ILP iteration count as `num_contradictions` (a third metric). For the pairs pipeline we use the actual contradiction pair count.

When `solve_contradictions=True`, additionally resolve the contradictions using the method specified by `conflict_resolution`.

**Rationale:** Both Exp 5a and 5b need contradiction counts. The closure construction cost is the same either way.

### 3. Dual ExperimentResults when `solve_contradictions=True` (resolving contradictions)

**Decision:** When `solve_contradictions=True`, the function produces TWO `ExperimentResults` objects:

1. **Pre-closure results** (`name_tag` + `"_pairs"`):
   - `predicted_tlinks` = raw LLM predictions (no closure).
   - `direct_predictions` = same as predicted_tlinks (all are direct).
   - `num_contradictions` = count from closure detection.
   - `corrected_tlinks` = empty, `inferred_tlinks` = empty.
   - Full metrics computed on raw predictions.

2. **Post-closure results** (`name_tag` + `"_pairs_closure"`):
   - `predicted_tlinks` = all TLinks from closure (direct + inferred + corrected).
   - `direct_predictions` = original LLM predictions.
   - `corrected_tlinks` = TLinks whose relation was changed by the resolver.
   - `inferred_tlinks` = TLinks derived by transitive closure.
   - `num_contradictions` = same count.
   - Full metrics computed on post-closure predictions.

**Return value:** When `solve_contradictions=True`, return a dict with keys `"pairs_results"` and `"closure_results"`. When `solve_contradictions=False`, return the single `ExperimentResults` (backward compatible).

**Flow per document:**
```
1. Predict all pairs across batches (existing loop)
   → doc_predicted_tlinks, doc_predictions_responses

2. Build TlinkClosure from doc.entities + doc_predicted_tlinks
   → count contradictions (always): len(closure.contradiction_pairs)

3. Create pre-closure DocumentResult:
   - predicted_tlinks = doc_predicted_tlinks
   - direct_predictions = {pair: tlink for each prediction}
   - num_contradictions = len(closure.contradiction_pairs)
   - compute_all()

4. If solve_contradictions=True:
   a. Resolve contradictions using conflict_resolution method
   b. Get all_tlinks from closure (direct + inferred)
   c. Identify inferred_tlinks = all_tlinks - direct_predictions
   d. Create post-closure DocumentResult:
      - predicted_tlinks = all closure TLinks
      - direct_predictions = original predictions
      - corrected_tlinks = corrections from resolver
      - inferred_tlinks = transitively inferred
      - num_contradictions = same count
      - compute_all()
```

### 4. Parameterized conflict resolution method

**Decision:** Add a `conflict_resolution: Literal["ilp", "ilp_confidence", "confidence", "naive"] = "ilp"` parameter to `run_pairs_classification()`. This controls how contradictions are resolved when `solve_contradictions=True`.

For now, only `"ilp"` is implemented (calls `closure.solve_contradictions_ilp()`). The other strategies will be added by change #4 in future_changes.md, after Experiment 4 determines the best method. If an unimplemented strategy is requested, raise `NotImplementedError` with a clear message.

**Rationale:**
- The parameter exists now so the function signature won't change later.
- Only `"ilp"` is wired up; calling with other values fails fast.
- After Experiment 4, we plug in the winner without touching the signature.

### 5. Fix `get_predictor` for pairs mode

**Decision:** Fix two bugs in `get_predictor()`:
- Remove `batch_mode=batch_mode` from the `BatchTLinkPredictor()` call (invalid kwarg).
- Add `confidence_mode=confidence_mode, confidence_calibrator=confidence_calibrator` to the `BatchTLinkPredictor()` call.

### 6. Load guidelines explicitly based on `start_point`

**Decision:** Load the correct guidelines file at the start of `run_pairs_classification`, just like `run_tlinks_extraction` does:
- `start_point=True` → `data/guidelines/start_points_guidelines.txt`
- `start_point=False` → `data/guidelines/tlinks_guidelines.txt`

Override `example.guidelines` with the explicitly loaded guidelines when calling the predictor. This avoids modifying `create_batch_examples`.

## Risks / Trade-offs

- **Risk:** Building `TlinkClosure` from raw predictions for large documents is O(n^2) in entities.
  - **Mitigation:** Same cost as `run_tlinks_extraction`; no new scalability concern.

- **Risk:** Post-hoc closure may produce different results than iterative closure (Exp 5 vs Exp 3) because iterative closure resolves contradictions incrementally.
  - **Mitigation:** This is the intended comparison of Experiment 5.

- **Risk:** Dual results doubles storage for `solve_contradictions=True` runs.
  - **Mitigation:** Experiment results are small relative to LLM API costs. Both results are needed for the Exp 5a/5b analysis.

## Open Questions

None — all design decisions resolved.
