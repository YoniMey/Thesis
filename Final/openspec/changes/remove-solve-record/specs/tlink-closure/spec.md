## REMOVED Requirements

### Requirement: SolveRecord Statistics Tracking

**Reason**: The `SolveRecord` class was never defined in the codebase. The `solve_contradictions_ilp()` method referenced it but this caused a `NameError` at runtime. All callers already discarded this return value.

**Migration**: Callers should update from `_, corrected_tlinks = solve_contradictions_ilp()` to `corrected_tlinks = solve_contradictions_ilp()`. The method now returns only `List[TLink]`.

#### Scenario: Method returns corrected tlinks directly
- **WHEN** `solve_contradictions_ilp()` is called
- **THEN** it SHALL return a `List[TLink]` containing corrected relations for problematic pairs
- **AND** it SHALL return an empty list if solving fails

## MODIFIED Requirements

### Requirement: ILP Contradiction Resolution

The `solve_contradictions_ilp()` method SHALL use Integer Linear Programming to find a globally consistent assignment of temporal relations that resolves all contradictions.

#### Scenario: Successful contradiction resolution
- **WHEN** contradictions exist in the temporal relation matrix
- **AND** the ILP solver finds an optimal solution
- **THEN** the method SHALL return a list of corrected TLinks

#### Scenario: Failed contradiction resolution
- **WHEN** the ILP solver fails to find an optimal solution
- **THEN** the method SHALL return an empty list
- **AND** SHALL print an error message
