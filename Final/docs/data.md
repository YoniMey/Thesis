# Data & Datasets

All data lives under `data/`. Processed experiment datasets are in `data/datasets/` as pickle files. Raw source files are in `data/raw/`.

---

## Dataset files — `data/datasets/`

All datasets are `Dict[str, Document]` keyed by document name. Built by running:

```bash
.venv\Scripts\python data/construct_datasets.py
```

| File | Docs | Mode | Source |
|------|------|------|--------|
| `timebankNT.pkl` | 35 | Full interval (5-way) | NT-converted TML + timebanck_corrected metadata + NT annotations |
| `timebankNT_start_point.pkl` | 36 | Start point (3-way) | Same ← **default dataset used in final experiments** |
| `timebank_dense.pkl` | 36 | Full interval | tieval dense + timebanck_corrected metadata |
| `timebank_dense_start_point.pkl` | 36 | Start point | Same |
| `timebank_corrected.pkl` | 183 | Full interval | Parsed from timebanck_corrected TMLs directly |
| `timebank_corrected_start_point.pkl` | 183 | Start point | Same |
| `matres_timebank.pkl` | ~182 | Start point | MATRES annotations + TempEval3 TMLs + timebanck_corrected metadata |
| `matres_platinum.pkl` | 20 | Start point | MATRES annotations + TempEval3 TMLs |

**Mode:**
- **Full interval**: 5 relations (BEFORE, AFTER, SIMULTANEOUS, INCLUDES, IS_INCLUDED) + UNKNOWN
- **Start point**: 3 relations (BEFORE, AFTER, SIMULTANEOUS) + UNKNOWN — focuses on event onset times only

---

## Raw sources — `data/raw/`

| Folder | Contents |
|--------|---------|
| `TimebankNT/` | NarrativeTime-converted TML files + NT annotation metadata |
| `TimebankNT/nt_converted_to_tml/a1/` | 36 `.tml` files with inline EVENT/TIMEX/TLINK/FACT_VALUE/NARRATIVE_CONTAINER XML |
| `MATRES/` | MATRES annotations: `timebank.txt` (~182 docs), `platinum.txt` (20 docs) |
| `tempeval_3/` | TempEval-3 source TML documents (used for MATRES metadata) |
| `timebanck_corrected/` | Corrected TimeBank 1.2 TML files (183 docs); provides rich event metadata |
| `narrative_time/` | NarrativeTime utility scripts |

---

## Data format examples

### TML file (NT format)

Input files in `data/raw/TimebankNT/nt_converted_to_tml/a1/`:

```xml
<?xml version="1.0" encoding="utf-8"?>
<TimeML>

ABC <TIMEX3 functionInDocument="CREATION_TIME" tid="t82" value="1998-01-08">19980108</TIMEX3>.1830.0711

  On the other hand, it's
  <EVENT class="OCCURRENCE" eid="e1">turning</EVENT>
  out to be another very
  <EVENT class="STATE" eid="e369">bad</EVENT> financial
  <TIMEX3 functionInDocument="NONE" tid="t83" value="P1W">week</TIMEX3>
  for Asia.

  <MAKEINSTANCE aspect="PROGRESSIVE" eiid="ei375" eventID="e1"
                polarity="POS" pos="VERB" tense="PRESENT"/>
  <FACT_VALUE eiid="ei375" fvid="1" value="CT+"/>
  <NARRATIVE_CONTAINER eiid="ei375" ncid="1" value="[B]"/>
  <TLINK lid="l1" relType="BEFORE" eventInstanceID="ei375"
         relatedToEventInstance="ei431"/>
</TimeML>
```

Key XML elements:
- `TIMEX3` — temporal expression; `functionInDocument="CREATION_TIME"` marks the DCT
- `EVENT` — event mention with class
- `MAKEINSTANCE` — instantiates an event with tense/aspect/polarity
- `FACT_VALUE` — NarrativeTime factuality annotation (`CT+`, `CT-`, `PR+`, etc.)
- `NARRATIVE_CONTAINER` — NarrativeTime event type (`[B]`=bounded, `[C]`=continuing, `{U}`=uncertain, etc.)
- `TLINK` — temporal link between two entity instances

### MATRES annotation format (`data/raw/MATRES/timebank.txt`)

```
ABC19980108  ei375  ei431  BEFORE
ABC19980108  ei379  ei380  SIMULTANEOUS
ABC19980108  ei380  t82    AFTER
```

Fields: `doc_name`, `source_eiid`, `target_eiid`, `relation`

MATRES relations map to: `BEFORE`, `AFTER`, `EQUAL` → `SIMULTANEOUS`, `VAGUE` → `UNKNOWN`

### Document object (Python)

After loading a dataset:

```python
from tre.utils.data_utils import load_dataset

docs = load_dataset("data/datasets/timebankNT_start_point.pkl")
doc = docs["ABC19980108.1830.0711"]

# Document properties
doc.name          # "ABC19980108.1830.0711"
doc.text          # "ABC 19980108.1830.0711 NEWS STORY On the other hand..."
doc.marked_text   # same text with <entity(e1)>turning</entity(e1)> markers

# Entities
doc.dct           # Timex(id="t82", value="1998-01-08", is_dct=True)
doc.events        # [Event(id="e1", text="turning", class_="OCCURRENCE"), ...]
doc.timexs        # [Timex(id="t82", ...), Timex(id="t83", value="P1W"), ...]

# Gold TLinks
doc.tlinks[0]     # TLink(source=ei375, target=ei431, relation=Relations.BEFORE)
doc.tlinks[0].source.eiid   # "ei375"
doc.tlinks[0].target.eiid   # "ei431"

# NarrativeTime annotations
doc.nt_annotations  # {"ei375": {"nt_type": "[B]", "factuality": "CT+"}, ...}
```

### Pickle loading — backward compatibility

Pickle files created before the project reorganization reference old module paths. Always use `load_dataset()`:

```python
from tre.utils.data_utils import load_dataset, split_dataset

# Never: pickle.load(open(..., "rb"))  ← will fail with ModuleNotFoundError
# Always:
docs = load_dataset("data/datasets/timebankNT_start_point.pkl")
```

`LegacyUnpickler` inside `load_dataset` automatically remaps old module paths to current ones.

---

## Dataset splits

```python
from tre.utils.data_utils import load_dataset, split_dataset

docs = load_dataset()
splits = split_dataset(docs, val_size=10)
```

| Split | Count | Criteria | Role |
|-------|-------|---------|------|
| `val` | 10 | not-small docs (> 1500 TLinks) | Config selection, calibration training, difficulty scoring |
| `big_test` | 4 | not-small docs | Final evaluation |
| `small_test` | 19 | small docs (≤ 1500 TLinks) | Main experiment evaluation |
| `excluded` | 3 | extremely large or problematic | Not used in experiments |

In `run_experiments_final.ipynb`: `test_docs = splits["big_test"] + splits["small_test"]` (23 docs total).

---

## construct_datasets.py — building datasets from scratch

Located at `data/construct_datasets.py`. Run to rebuild all 8 pkl files:

```bash
.venv\Scripts\python data/construct_datasets.py
# or rebuild a specific dataset:
.venv\Scripts\python data/construct_datasets.py --dataset timebankNT
```

### Key components

```python
@dataclass
TimebankMetadata:
    doc_name: str
    events: Dict[str, Dict[str, Any]]      # eid → event attributes
    instances: Dict[str, Dict[str, Any]]   # eiid → instance attributes
    timexes: Dict[str, Dict[str, Any]]     # tid → timex attributes
    signals: Dict[str, Dict[str, Any]]     # sid → signal attributes

parse_timebank_tml(file_path: Path) -> Optional[TimebankMetadata]
# Parses a TimeBank 1.2 TML file to extract rich entity metadata.
# Returns None on parse failure.

load_all_timebank_metadata(timebank_dir: Path) -> Dict[str, TimebankMetadata]
# Loads metadata from all TML files in a directory.

enrich_document_with_metadata(doc: Document, tb_metadata: TimebankMetadata) -> Document
# Copies tense, aspect, class, polarity attributes from TimeBank TML
# into the Document's Event/Timex objects (NT-converted docs lack this info).
```

### Build pipeline per dataset

**TimebankNT:**
1. Parse NT TML files from `data/raw/TimebankNT/nt_converted_to_tml/a1/`
2. Load TimeBank metadata from `data/raw/timebanck_corrected/`
3. Enrich NT documents with TimeBank metadata
4. Save as `timebankNT.pkl` and `timebankNT_start_point.pkl`

**TimeBank-Dense:**
1. Load via `tieval.datasets.read("timebank-dense")`
2. Enrich with `timebanck_corrected` metadata
3. Save as `timebank_dense.pkl` and `timebank_dense_start_point.pkl`

**TimeBank-Corrected:**
1. Parse all 183 TML files from `data/raw/timebanck_corrected/`
2. No enrichment needed (already has full metadata)
3. Save as `timebank_corrected.pkl` and `timebank_corrected_start_point.pkl`

**MATRES:**
1. Parse `data/raw/MATRES/timebank.txt` or `platinum.txt`
2. Load source text/entities from `data/raw/tempeval_3/`
3. Enrich with `timebanck_corrected` metadata
4. Map MATRES relations: `EQUAL` → `SIMULTANEOUS`, `VAGUE` → `UNKNOWN`
5. Save as `matres_timebank.pkl` or `matres_platinum.pkl`

---

## Guidelines — `data/guidelines/`

Text files passed as context to the LLM during prediction:

- `tlinks_guidelines.txt` — full interval relation guidelines (5-way)
- `start_points_guidelines.txt` — start-point relation guidelines (3-way)
- `isolated_entity_guidelines.txt` — guidelines for predicting isolated entity relations

Loaded in `experiments_utils.py` and passed to `IterativeTLinkExtractor` / `BatchTLinkPredictor` via the `guidelines` argument.
