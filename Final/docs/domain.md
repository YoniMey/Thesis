# Domain Layer — `src/tre/domain/`

Core data structures, TimeML parsing, and temporal reasoning logic.

---

## entities.py

All entities inherit from `Entity`, compatible with the `tieval` evaluation framework.

### `Entity` — base class

```python
Entity(id: str, text: str, offsets: Tuple[int, int], tieval_entity=None)
```

- `id` — TimeML ID (e.g., `"e1"`, `"t82"`)
- `text` — surface text span
- `offsets` — `(start, end)` character offsets in document text
- `__hash__`, `__eq__`, `__lt__` (sorted by offset), `format_str()`

---

### `Timex` — temporal expression

```python
Timex(id, text, offsets, type, value, is_dct,
      tieval_timex=None, dict_format=None)
```

- `type` — `"DATE"`, `"TIME"`, `"DURATION"`, `"SET"`
- `value` — ISO 8601 normalized value (e.g., `"1998-01-08"`, `"P3M"`, `"PRESENT_REF"`)
- `is_dct` — `True` if this is the document creation time (DCT)
- `.to_dict()` → serializable dict

**TimeML source:**
```xml
<TIMEX3 functionInDocument="CREATION_TIME" tid="t82" value="1998-01-08">19980108</TIMEX3>
```
**Result:** `Timex(id="t82", text="19980108", type="DATE", value="1998-01-08", is_dct=True)`

---

### `Event` — event mention

```python
Event(id, text, offsets, class_, tense, pos,
      tieval_event=None, dict_format=None, nt_type=None)
```

- `class_` — `OCCURRENCE`, `STATE`, `I_STATE`, `REPORTING`, `ASPECTUAL`, `PERCEPTION`, `I_ACTION`
- `tense` — `PAST`, `PRESENT`, `FUTURE`, `NONE`, `INFINITIVE`
- `pos` — `VERB`, `NOUN`, `ADJECTIVE`, `OTHER`
- `nt_type` — NarrativeTime event type code (optional, e.g., `"[B]"`, `"[C]"`, `"{U}"`)
- `.add_instance(EventInstance)` — registers an EventInstance
- `.get_instance_by_eiid(eiid: str)` → `EventInstance`
- `.to_dict()` → serializable dict

**TimeML source:**
```xml
<EVENT class="OCCURRENCE" eid="e1">turning</EVENT>
```

---

### `EventInstance` — specific event occurrence

A TimeML `MAKEINSTANCE` element. One `Event` can have multiple `EventInstance`s.

```python
@dataclass
EventInstance(eiid: str, event: Event, tense: str, aspect: str,
              polarity: str, pos: str, modality: str = "")
```

- `eiid` — event instance ID (e.g., `"ei375"`)
- Auto-registers with parent `event` on creation
- `.format_str()`, `.to_dict()`

**TimeML source:**
```xml
<MAKEINSTANCE aspect="PROGRESSIVE" eiid="ei375" eventID="e1"
              polarity="POS" pos="VERB" tense="PRESENT"/>
```

---

### `TLink` — temporal link

Directed temporal relationship between two entities.

```python
TLink(source, target, relation, id=None, tieval_tlink=None,
      explanation=None, confidence_score=None, calibrated_confidence_score=None)
```

- `source`, `target` — `EventInstance` or `Timex`
- `relation` — `Relations` enum value
- `confidence_score` — raw LLM confidence (0–100 scale)
- `calibrated_confidence_score` — post-calibration probability (0–1)
- `explanation` — LLM's reasoning text (optional)
- `TLink.get_id(source, target, relation)` → unique string ID
- `.format_str()` → `"turning --BEFORE--> week"`

---

### `Signal` — temporal signal word

```python
Signal(id, text, offsets, dict_format=None)
```

Words like "before", "during", "after" that signal temporal relationships.

---

## temporal_relations.py

Temporal relation algebra using bitwise enums (Python `enum.Flag`).

### `Relations` enum

```python
class Relations(enum.Flag):
    CONTRADICTION       = 0      # No valid relation (default/empty)
    BEFORE              = auto()
    AFTER               = auto()
    SIMULTANEOUS        = auto()
    INCLUDES            = auto()
    IS_INCLUDED         = auto()
    # Compound uncertainty states:
    UNKNOWN             = BEFORE | AFTER | SIMULTANEOUS | INCLUDES | IS_INCLUDED
    UNKNOWN_START_POINT = BEFORE | AFTER | SIMULTANEOUS  # used in start-point mode
```

Relations can be combined with `|` for multi-relation uncertainty, e.g., `Relations.BEFORE | Relations.AFTER`.

`.is_single_relation()` → `True` if exactly one bit is set.

### Key functions

```python
all_relations(include_unknown=True, start_point=False) -> List[Relations]
# Returns valid relation list for use in experiments.
# start_point=True: [BEFORE, AFTER, SIMULTANEOUS, UNKNOWN_START_POINT]
# start_point=False: [BEFORE, AFTER, SIMULTANEOUS, INCLUDES, IS_INCLUDED, UNKNOWN]

get_relation(rel: Union[str, int, Relations]) -> Relations
# Converts any format to Relations enum.
# "BEFORE" → Relations.BEFORE

get_relation_string(relation: Relations) -> str
# Inverse: Relations.BEFORE → "BEFORE"

get_inverse_relation(relation: Relations) -> Relations
# BEFORE ↔ AFTER, INCLUDES ↔ IS_INCLUDED, SIMULTANEOUS → SIMULTANEOUS

get_separate_relations(relation: Relations, exclude_unknown=False, start_point=False) -> List[Relations]
# Splits bitflag into individual single relations.
# Relations.UNKNOWN → [BEFORE, AFTER, SIMULTANEOUS, INCLUDES, IS_INCLUDED]

is_sub_relation(sub: Relations, container: Relations) -> bool
# True if sub is bitwise contained in container.
# is_sub_relation(BEFORE, UNKNOWN) → True
```

---

## document.py

### `Document` — main document container

```python
Document(
    name: str,
    text: str,
    entities: List[Entity],
    tlinks: List[TLink],
    language: str = "en",
    tieval_doc=None,
    html_path: str = None,
    create_closure: bool = False,
    ignore_event_instances: bool = False,
    start_point: bool = False,
    isolation_threshold: float = 0.5,
    nt_annotations: Dict = None
)
```

**Properties:**
- `.entities` — all Entity objects
- `.events` — only Event objects
- `.timexs` — only Timex objects
- `.signals` — Signal objects
- `.tlinks` — gold-annotation TLink list
- `.dct` — document creation time Timex (`is_dct=True`)
- `.marked_text` — text with `<entity(id)>` markers inserted around each entity span

**Methods:**

```python
doc.create_closure() -> TlinkClosure
# Builds a TlinkClosure from gold tlinks. Used for transitive reasoning.

doc.is_isolated(entity: Entity, threshold: float = 0.5) -> bool
# True if >= threshold fraction of entity's TLinks are UNKNOWN.

doc.get_pairs_for_classification(all_pairs=False, formatted=False)
# Returns entity pairs for LLM prediction.
# all_pairs=False: only pairs with gold TLinks
# formatted=True: returns (text_a, text_b) strings

doc.to_dspy_format(task: str, guidelines: str) -> dspy.Example
# Converts document to a DSPy example for LLM prediction input.

doc.to_dict() -> dict
# Full serialization for JSON saving.
```

**Example:**

```python
from tre.utils.data_utils import load_dataset

docs = load_dataset("data/datasets/timebankNT_start_point.pkl")
doc = list(docs.values())[0]

print(doc.name)         # "ABC19980108.1830.0711"
print(len(doc.events))  # ~45
print(len(doc.timexs))  # ~8
print(len(doc.tlinks))  # ~312
print(doc.dct.value)    # "1998-01-08"

closure = doc.create_closure()
```

---

## parser.py

Parses TimeML XML files into domain objects.

```python
from_timeml_file(file_path: str) -> Tuple[str, str, List[Entity], List[TLink], str]
# Returns: (doc_name, full_text, entities, tlinks, language)
```

Supports two TimeML formats automatically:
- **TimeBank 1.2** — has `<TEXT>` wrapper, explicit character offsets
- **NT (NarrativeTime)** — inline XML with entities interspersed in raw text, no explicit offsets

Handles malformed XML gracefully. Uses `_is_timebank_format(root)` to detect format.

**Example TML structure (NT format):**
```xml
<TimeML>
  It's <EVENT class="OCCURRENCE" eid="e1">turning</EVENT> out to be a bad
  <TIMEX3 tid="t83" value="P1W">week</TIMEX3> for Asia.

  <MAKEINSTANCE eiid="ei375" eventID="e1" tense="PRESENT" aspect="PROGRESSIVE"
                polarity="POS" pos="VERB"/>
  <TLINK lid="l1" relType="BEFORE" eventInstanceID="ei375"
         relatedToTime="t83"/>
  <FACT_VALUE eiid="ei375" fvid="1" value="CT+"/>
</TimeML>
```

---

## tlink_closure.py

Computes transitive closure over TLinks using Allen's interval algebra lookup tables.

### `TlinkClosure`

```python
TlinkClosure(
    entities: List[Entity],
    tlinks: List[TLink],
    start_point: bool = False,
    confidence_calibrator=None,
    conflict_resolution: Literal["accumulate", "confidence"] = "accumulate",
    confidence_threshold: float = 0.0
)
```

**Properties:**
- `.initial_tlinks` — input TLinks before closure
- `.added_tlinks` — TLinks inferred by transitivity rules
- `.all_tlinks` — complete set (initial + added)
- `.contradiction` — `True` if any contradiction was detected
- `.entity_to_idx`, `.idx_to_entity` — bidirectional entity↔index mapping

**Methods:**

```python
closure.calculate_closure()
# Main method. Fills all_tlinks by repeatedly applying:
#   relation(A,B) ∘ relation(B,C) → relation(A,C)
# Uses a precomputed 32×32 lookup table for standard mode,
# or 8×8 table for start-point mode.

closure.get_tlinks(relation_mode: str) -> List[TLink]
# "single"   → only definite (non-UNKNOWN) relations
# "multi"    → only UNKNOWN/uncertain relations
# "unknown"  → alias for "multi"
# "all"      → everything

closure.set_difficulty_scorer(scorer: DifficultyStrategy)
# Injects a DifficultyStrategy for easy-first batch ordering.

closure.calibrate_all_tlinks()
# Applies confidence_calibrator to all TLinks in place,
# setting calibrated_confidence_score on each TLink.
```

### `Trace` — provenance enum

Tracks how each relation was established:

| Value | Meaning |
|-------|---------|
| `initial` | From input TLinks |
| `added` | Inferred by transitivity |
| `closure` | Set during closure pass |
| `contradiction` | Involved in a detected contradiction |
| `locked` | Fixed, cannot be changed |
| `fallback` | Set as fallback when contradiction unresolvable |
| `inverse` | Set as the inverse of another relation |

### `Chain`

Represents a transitivity rule: `entity_A --r1--> entity_B --r2--> entity_C ⟹ entity_A --r3--> entity_C`

---

## temporal_ilp.py

Resolves temporal contradictions using Integer Linear Programming (PuLP library).

### `TemporalILP`

```python
TemporalILP(
    lookup_table: np.ndarray,
    entity_to_idx: Dict,
    idx_to_entity: Dict,
    start_point: bool = False
)
```

**When it's used:** After `TlinkClosure.calculate_closure()` sets `.contradiction = True`, `IterativeTLinkExtractor` calls the ILP solver to find the globally consistent assignment with maximum confidence weight.

**ILP formulation:**
- Binary variable `I_{i,j}^r` = 1 if pair (i,j) is assigned relation r
- Objective: maximize Σ confidence(i,j,r) · I_{i,j}^r
- Constraints: uniqueness per pair, inverse symmetry, transitivity (from lookup table)

```python
ilp = TemporalILP(lookup_table, entity_to_idx, idx_to_entity)
ilp.set_problem(current_matrix, contradiction_tlinks_dict, confidence_weights)
ilp.solve(solver_name="HiGHS", time_limit=60, verbose=False)

corrected = ilp.get_corrected_tlinks()  # List[TLink]
stats = ilp.get_stats()                 # {"status", "objective", "solve_time"}
```

Supported solvers: HiGHS (default), CBC, GUROBI.
