## 1. Fix bugs in `get_predictor` for pairs mode

- [x] 1.1 Remove `batch_mode=batch_mode` from the `BatchTLinkPredictor()` call in `get_predictor()` — `BatchTLinkPredictor` does not accept this parameter (latent TypeError)
- [x] 1.2 Add `confidence_mode=confidence_mode, confidence_calibrator=confidence_calibrator` to the `BatchTLinkPredictor()` call in `get_predictor()` — currently silently ignored for pairs mode

## 2. Fix `start_point` propagation in `run_pairs_classification`

- [x] 2.1 Pass `start_point=start_point` to `DocumentResult(...)` constructor (currently missing at line 251)
- [x] 2.2 Pass `start_point=start_point` to `ExperimentResults(...)` constructor (currently missing at line 247)

## 3. Load correct guidelines based on `start_point`

- [x] 3.1 At the start of `run_pairs_classification`, load guidelines from `start_points_guidelines.txt` or `tlinks_guidelines.txt` based on `start_point` (same pattern as `run_tlinks_extraction`)
- [x] 3.2 Use the explicitly loaded guidelines when calling the predictor, instead of `example.guidelines` from `create_batch_examples` (which always loads `tlinks_guidelines.txt`)

## 4. Add `solve_contradictions` parameter and post-hoc closure

- [x] 4.1 Add `solve_contradictions: bool = False` parameter to `run_pairs_classification()` signature
- [x] 4.2 Add `conflict_resolution: Literal["ilp", "ilp_confidence", "confidence", "naive"] = "ilp"` parameter (only `"ilp"` implemented for now; others raise `NotImplementedError`)
- [x] 4.3 After the per-batch prediction loop for each document, build a `TlinkClosure` from the document's entities and all `doc_predicted_tlinks`
- [x] 4.4 Run contradiction detection: `reset_contradiction(mode="before")` → `update_tlinks(doc_predicted_tlinks, mode="add", skip_contradiction=True)` → `reset_contradiction(mode="after")`
- [x] 4.5 Store contradiction count using actual contradiction pairs: `doc_result.set_num_contradictions(len(closure.contradiction_pairs))`

## 5. Implement dual results for `solve_contradictions=True`

- [x] 5.1 Create a **pre-closure** `DocumentResult` with raw predictions, `direct_predictions`, contradiction count, and compute metrics
- [x] 5.2 Add pre-closure `DocumentResult` to a pre-closure `ExperimentResults` object (name_tag: `"{name_tag}_pairs"`)
- [x] 5.3 When `solve_contradictions=True`: resolve contradictions using `conflict_resolution` method, then create a **post-closure** `DocumentResult` with:
  - `predicted_tlinks` = all TLinks from closure
  - `direct_predictions` = original LLM predictions
  - `corrected_tlinks` = TLinks corrected by the resolver
  - `inferred_tlinks` = transitively inferred TLinks (closure output minus direct predictions)
  - `num_contradictions` = same count as pre-closure
- [x] 5.4 Add post-closure `DocumentResult` to a post-closure `ExperimentResults` object (name_tag: `"{name_tag}_pairs_closure"`)
- [x] 5.5 Save both `ExperimentResults` (pickle + JSON) and return both in the function output

## 6. Update return value and save logic

- [x] 6.1 When `solve_contradictions=False`: return single `ExperimentResults` (backward compatible)
- [x] 6.2 When `solve_contradictions=True`: return `{"pairs_results": ExperimentResults, "closure_results": ExperimentResults}`
- [x] 6.3 Use correct `mode` string for `to_json()`: `"start_point_pairs"` when `start_point=True`, `"pairs"` otherwise
