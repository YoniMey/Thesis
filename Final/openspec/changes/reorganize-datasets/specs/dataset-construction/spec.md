## ADDED Requirements

### Requirement: Data Folder Organization

The `data/` directory SHALL follow a two-tier structure separating raw sources from final experiment-ready datasets.

- Raw source files SHALL reside under `data/raw/` with subdirectories: `TimebankNT/`, `MATRES/`, `tempeval_3/`, `timebanck_corrected/`, `narrative_time/`
- Final pickle files SHALL reside under `data/datasets/`
- Annotation guidelines SHALL remain at `data/guidelines/`

#### Scenario: Dataset directory structure

- **GIVEN** the project data folder
- **WHEN** a user inspects `data/datasets/`
- **THEN** it SHALL contain: `timebankNT.pkl`, `timebankNT_start_point.pkl`, `timebank_dense.pkl`, `timebank_dense_start_point.pkl`, `timebank_corrected.pkl`, `timebank_corrected_start_point.pkl`, `matres_timebank.pkl`, `matres_platinum.pkl`

### Requirement: Dataset Construction Script

A script at `data/construct_datasets.py` SHALL build all 8 dataset pkl files from raw sources in `data/raw/`.

- The script SHALL be executable standalone (`python data/construct_datasets.py`)
- Each dataset builder SHALL print statistics (document count, entity counts, tlink counts, metadata coverage)
- All pkl files SHALL store `Dict[str, Document]` keyed by document name

#### Scenario: Full rebuild

- **WHEN** `python data/construct_datasets.py` is executed
- **THEN** all 8 pkl files SHALL be created in `data/datasets/`
- **AND** statistics SHALL be printed for each dataset

### Requirement: TimebankNT Dataset

The TimebankNT dataset SHALL be built from cleaned NarrativeTime-converted TimeML files enriched with TimeBank metadata and NarrativeTime annotations.

- Full-interval variant (`timebankNT.pkl`) SHALL use source TMLs from `raw/TimebankNT/nt_converted_to_tml/a1_cleaned/` with `start_point=False` (35 docs)
- Start-point variant (`timebankNT_start_point.pkl`) SHALL use source TMLs from `raw/TimebankNT/nt_converted_to_tml/a1_start_point_cleaned/` with `start_point=True` (36 docs)
- Events SHALL be enriched with class_, tense, aspect, pos, polarity, modality from `raw/timebanck_corrected/` TML files
- Timexes SHALL be enriched with type and value from `raw/timebanck_corrected/` TML files
- NarrativeTime annotations SHALL be loaded from `raw/TimebankNT/nt_metadata_a1.json` and attached via `set_nt_annotations_bulk()`

#### Scenario: TimebankNT full-interval build

- **WHEN** `build_timebankNT(start_point=False)` is called
- **THEN** 35 Document objects SHALL be created with `start_point=False`
- **AND** each Document SHALL have `tlink_closure` computed
- **AND** events SHALL have `class_` populated from TimeBank metadata

#### Scenario: TimebankNT start-point build

- **WHEN** `build_timebankNT(start_point=True)` is called
- **THEN** 36 Document objects SHALL be created with `start_point=True`
- **AND** no TLink SHALL have relation INCLUDES or IS_INCLUDED

### Requirement: TimeBank-Dense Dataset

The TimeBank-Dense dataset SHALL be built from tieval library's `timebank_dense` dataset, enriched with TimeBank metadata.

- Full-interval variant (`timebank_dense.pkl`): 36 docs with `start_point=False`
- Start-point variant (`timebank_dense_start_point.pkl`): 36 docs with `start_point=True`
- Documents SHALL be constructed via `Document(tieval_doc=..., start_point=..., create_closure=True)`
- Events SHALL be enriched with metadata from `raw/timebanck_corrected/` TML files

#### Scenario: TimeBank-Dense build with enrichment

- **WHEN** `build_timebank_dense(start_point=False)` is called
- **THEN** 36 Document objects SHALL be created
- **AND** events SHALL have `class_` and `tense` populated from timebanck_corrected metadata

### Requirement: TimeBank-Corrected Dataset

The TimeBank-Corrected dataset SHALL be built by parsing `raw/timebanck_corrected/*.tml` files directly.

- Full-interval variant (`timebank_corrected.pkl`): 183 docs with `start_point=False`
- Start-point variant (`timebank_corrected_start_point.pkl`): 183 docs with `start_point=True`
- Files SHALL be parsed via `Document(html_path=..., start_point=..., create_closure=True)`
- The parser SHALL route these files to `_parse_nt_format()` (no `<TEXT>` wrapper detected)
- No additional enrichment SHALL be needed (metadata is already in MAKEINSTANCE tags)

#### Scenario: TimeBank-Corrected direct parsing

- **GIVEN** a timebanck_corrected TML file without `<TEXT>` wrapper or offset attributes
- **WHEN** `Document(html_path=file_path)` is called
- **THEN** text SHALL be extracted with entity offsets calculated from inline positions
- **AND** `marked_text` SHALL contain entity markers at correct positions
- **AND** TLinks SHALL be parsed from TLINK tags in the file

### Requirement: MATRES-TimeBank Dataset

The MATRES-TimeBank dataset SHALL be built from MATRES `timebank.txt` annotations overlaid on TempEval3 source documents, enriched with TimeBank metadata.

- Output: `matres_timebank.pkl` with ~182 docs, `start_point=True`
- For each document in MATRES `timebank.txt`:
  1. Parse the corresponding TempEval3 TML file for document structure (text, entities with offsets, MAKEINSTANCE for eiid mapping)
  2. Map MATRES eiids to events: MATRES bare numeric eiid `N` corresponds to TempEval3 `eiid="eiN"`
  3. Create TLinks from MATRES annotations with relation mapping: BEFORE→BEFORE, AFTER→AFTER, EQUAL→SIMULTANEOUS, VAGUE→UNKNOWN_START_POINT
- Events SHALL be enriched with metadata from `raw/timebanck_corrected/` TML files

#### Scenario: MATRES eiid to Event mapping

- **GIVEN** MATRES annotation `(docid, "predicted", "tried", 415, 417, BEFORE)`
- **AND** TempEval3 TML has `<MAKEINSTANCE eid="e1" eiid="ei415">` and `<MAKEINSTANCE eid="e2" eiid="ei417">`
- **WHEN** the MATRES annotation is processed
- **THEN** a TLink SHALL be created with source=Event("predicted") and target=Event("tried") and relation=BEFORE

#### Scenario: MATRES relation mapping

- **GIVEN** MATRES relation "EQUAL"
- **WHEN** mapped to the Relations enum
- **THEN** it SHALL become `Relations.SIMULTANEOUS`

#### Scenario: MATRES relation mapping for VAGUE

- **GIVEN** MATRES relation "VAGUE"
- **WHEN** mapped to the Relations enum
- **THEN** it SHALL become `Relations.UNKNOWN_START_POINT`

### Requirement: MATRES-Platinum Dataset

The MATRES-Platinum dataset SHALL be built from MATRES `platinum.txt` annotations overlaid on TempEval3 test documents.

- Output: `matres_platinum.pkl` with 20 docs, `start_point=True`
- Same construction process as MATRES-TimeBank but using `raw/tempeval_3/test/` for source TMLs
- The name mismatch `nyt_20130321_sarcozy` (MATRES) → `nyt_20130321_sarkozy` (TempEval3) SHALL be handled
- No timebanck_corrected enrichment (platinum docs are 2013 news, not in TimeBank corpus)

#### Scenario: MATRES-Platinum name mismatch handling

- **GIVEN** MATRES platinum.txt contains doc name `nyt_20130321_sarcozy`
- **AND** TempEval3 test directory contains `nyt_20130321_sarkozy.tml`
- **WHEN** the MATRES annotation is processed
- **THEN** the correct TempEval3 file SHALL be found via name mapping

### Requirement: Metadata Enrichment

Datasets built from non-timebanck_corrected sources SHALL be enriched with metadata from `raw/timebanck_corrected/` TML files where document names overlap.

- Enrichment SHALL use text-based matching as fallback when entity IDs differ between sources
- Event fields enriched: class_, tense, aspect, pos, polarity, modality
- Timex fields enriched: timex_type, value
- Enrichment SHALL NOT overwrite existing non-None values

#### Scenario: Cross-source enrichment

- **GIVEN** a Document from tieval with Event(id="e1", text="predicted", class_=None)
- **AND** timebanck_corrected has Event(eid="e1", class_="I_ACTION")
- **WHEN** enrichment is applied
- **THEN** the event SHALL have `class_="I_ACTION"`

#### Scenario: ID mismatch fallback to text matching

- **GIVEN** a Document with Event(id="0", text="predicted", class_=None)
- **AND** timebanck_corrected has Event(eid="e1", text="predicted", class_="I_ACTION")
- **WHEN** direct ID match fails and text-based matching is attempted
- **THEN** the event SHALL be matched by normalized text and enriched with `class_="I_ACTION"`
