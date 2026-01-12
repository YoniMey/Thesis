# Change: Remove SolveRecord from tlink_closure.py

## Why
The `SolveRecord` class is referenced in `solve_contradictions_ilp()` but was never defined in the codebase. This causes a `NameError` at runtime. The class was likely removed or renamed in a previous refactoring but its usages in `tlink_closure.py` were not cleaned up.

## What Changes
- Remove all references to `SolveRecord` from `solve_contradictions_ilp()` method
- Simplify the method to return only `List[TLink]` (the corrected tlinks)
- Update callers in `dspy_tlinks.py` that currently unpack a tuple (they already discard the first value with `_`)

## Impact
- Affected code: 
  - `src/tre/domain/tlink_closure.py` - method `solve_contradictions_ilp()`
  - `src/tre/extraction/dspy_tlinks.py` - two call sites (lines ~319 and ~539)
- No breaking changes for external consumers since callers already ignore the `SolveRecord` return value
