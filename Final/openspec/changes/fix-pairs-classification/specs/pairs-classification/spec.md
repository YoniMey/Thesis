## ADDED Requirements

### Requirement: Pairs Classification Start-Point Support
`run_pairs_classification()` SHALL pass the `start_point` parameter to all `DocumentResult` and `ExperimentResults` constructors, and SHALL load the correct guidelines file based on `start_point`, so that metrics are computed using the correct relation set.

#### Scenario: Start-point mode uses correct relations and guidelines
- **WHEN** `run_pairs_classification` is called with `start_point=True`
- **THEN** all `DocumentResult` instances are constructed with `start_point=True`
- **AND** `ExperimentResults` is constructed with `start_point=True`
- **AND** guidelines are loaded from `start_points_guidelines.txt`
- **AND** computed metrics exclude containment relations (INCLUDES, IS_INCLUDED)

#### Scenario: Full-interval mode uses correct relations and guidelines
- **WHEN** `run_pairs_classification` is called with `start_point=False`
- **THEN** all `DocumentResult` instances are constructed with `start_point=False`
- **AND** guidelines are loaded from `tlinks_guidelines.txt`
- **AND** computed metrics include all six relation types

### Requirement: Post-Hoc Contradiction Detection
`run_pairs_classification()` SHALL always build a `TlinkClosure` from all predicted TLinks after batch processing completes for each document, detect contradictions, and store the count of actual contradiction pairs (matrix cells with `Relations.CONTRADICTION`) in `DocumentResult.num_contradictions`.

#### Scenario: Contradictions detected in raw predictions
- **WHEN** batch processing completes for a document
- **AND** the document's raw predictions contain transitivity violations
- **THEN** a `TlinkClosure` is built from the document's entities and predicted TLinks
- **AND** `doc_result.num_contradictions` is set to `len(closure.contradiction_pairs)` (actual contradictory matrix pairs)
- **AND** this happens regardless of the `solve_contradictions` parameter value

### Requirement: Post-Hoc Closure with Dual Results
`run_pairs_classification()` SHALL accept `solve_contradictions: bool = False` and `conflict_resolution: Literal["ilp", "ilp_confidence", "confidence", "naive"] = "ilp"` parameters. When `solve_contradictions=True`, the function SHALL produce and save two separate `ExperimentResults`: one for raw pair predictions (pre-closure) and one for predictions after contradiction resolution (post-closure). Only `"ilp"` is implemented initially; other values SHALL raise `NotImplementedError`.

#### Scenario: solve_contradictions=True produces dual results
- **WHEN** `run_pairs_classification` is called with `solve_contradictions=True`
- **THEN** two `ExperimentResults` are saved:
  - Pre-closure: raw pair predictions with contradiction count and full metrics
  - Post-closure: predictions after contradiction resolution with corrected/inferred TLinks and full metrics
- **AND** the function returns both results as `{"pairs_results": ExperimentResults, "closure_results": ExperimentResults}`

#### Scenario: Post-closure results track TLink categories
- **WHEN** `solve_contradictions=True` and contradictions exist
- **THEN** the post-closure `DocumentResult` contains:
  - `direct_predictions`: original LLM predictions
  - `corrected_tlinks`: TLinks whose relation was changed by the resolver
  - `inferred_tlinks`: TLinks derived by transitive closure (not directly predicted)
  - `predicted_tlinks`: all TLinks from the final closure state

#### Scenario: Unimplemented conflict resolution method
- **WHEN** `solve_contradictions=True` and `conflict_resolution` is not `"ilp"`
- **THEN** a `NotImplementedError` is raised with a message indicating the method is pending Experiment 4 results

#### Scenario: solve_contradictions=False returns single result
- **WHEN** `run_pairs_classification` is called with `solve_contradictions=False` (default)
- **THEN** one `ExperimentResults` is saved and returned (backward compatible)
- **AND** `doc_result.num_contradictions` is populated from contradiction detection
- **AND** no TLinks are corrected or inferred

### Requirement: Correct Parameter Forwarding in get_predictor
`get_predictor()` SHALL correctly forward `confidence_mode` and `confidence_calibrator` to `BatchTLinkPredictor` in pairs mode, and SHALL NOT pass unsupported parameters (`batch_mode`).

#### Scenario: Pairs mode receives confidence parameters
- **WHEN** `get_predictor` is called with `mode="pairs"` and `confidence_mode=True`
- **THEN** `BatchTLinkPredictor` is constructed with `confidence_mode=True` and the provided `confidence_calibrator`
- **AND** no `batch_mode` parameter is passed to `BatchTLinkPredictor`
