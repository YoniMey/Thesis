# Tasks: Reorganize Datasets

## 1. Parser fix

- [x] 1.1 In `src/tre/domain/parser.py` `_parse_events()` (line 302-303): change `else: offsets = entity_offsets.get(event_id)` to `elif entity_offsets is not None: offsets = entity_offsets.get(event_id)`
- [x] 1.2 In `src/tre/domain/parser.py` `_parse_timexs()` (line 348-349): same null-check fix
- [x] 1.3 Verify: parse a TempEval3 file (`data/tempeval_3/train/TBAQ-cleaned/ABC19980120.1830.0957.tml`) successfully with `Document(html_path=...)`
- [x] 1.4 In `src/tre/domain/document.py` `__init__()`: after `self.dct` is set (all three init paths), if `self.dct` has `offsets=None`, prepend `"Document Creation Time: {dct.text}\n"` to `self.text`, set `self.dct.offsets` to the span of the DCT text within that prefix, and **shift all existing entity offsets forward** by the prefix length (for every entity in `self.entities` that has non-None offsets). This ensures the DCT is visible in `marked_text` and all entity offsets remain correct after the text shift. Must happen before `_get_marked_text()` (line 80) and `create_closure()` (line 90).
- [x] 1.5 Verify: parse a TempEval3 file and confirm: (a) DCT appears in `marked_text` as `<19980120(t0)>`, (b) all other entity markers still align with their text spans, (c) closure computes without error

### Task 1 Implementation Summary

**Files modified:**

1. `src/tre/domain/parser.py` (lines 302, 348):
   - `_parse_events()`: `else:` → `elif entity_offsets is not None:` — prevents `AttributeError` when `entity_offsets` is `None` (TempEval3/TimeBank format where offsets come from XML attributes, not a precomputed dict).
   - `_parse_timexs()`: same fix.

2. `src/tre/domain/document.py` (lines 78–87, new block):
   - Added DCT text injection in `__init__()`, between the three init paths and `_get_marked_text()`.
   - When `self.dct` exists with `offsets=None`: prepends `"Document Creation Time: {dct.text}\n"` to `self.text`, shifts all existing entity offsets forward by the prefix length, and sets `self.dct.offsets` to `(24, 24 + len(dct.text))`.
   - Skipped when DCT already has offsets (e.g., NT format).

3. `src/tre/domain/tlink_closure.py` (line 543–548):
   - `_get_text_position()`: added null-check — returns `-1` when `entity.offsets` is `None`. This is a safety fallback; with the DCT injection above, this path should no longer be hit in practice.

4. `experiments/experiments_utils.py` (line 738):
   - `run_isolation_experiment()`: changed `[entity.offsets[0], entity.offsets[1]]` to `[entity.offsets[0], entity.offsets[1]] if entity.offsets else None`. Safety fix for entities that might still lack offsets.

**Verification:**
- Parsed 5 TempEval3 files from `data/tempeval_3/train/TBAQ-cleaned/` — all produce correct DCT in `marked_text`, zero offset mismatches, closure computes successfully.
- Existing TimebankNT dataset (`timebankNT_start_point_docs_cleaned_2.pkl`) unaffected — DCT already has offsets, injection is skipped.

---

## 2. Folder reorganization

- [x] 2.1 Create `data/datasets/` and `data/raw/` directories
- [x] 2.2 Move `data/TimebankNT` → `data/raw/TimebankNT`
- [x] 2.3 Move `data/MATRES` → `data/raw/MATRES`
- [x] 2.4 Move `data/tempeval_3` → `data/raw/tempeval_3`
- [x] 2.5 Move `data/timebanck_corrected` → `data/raw/timebanck_corrected`
- [x] 2.6 Move `data/narrative_time` → `data/raw/narrative_time`
- [x] 2.7 Move `data/a1_documents_with_nt.pkl` → `data/_deprecated/` (recovery instead of delete)
- [x] 2.8 Move old pkl files from `data/raw/TimebankNT/` → `data/_deprecated/` (4 stale variants, recovery instead of delete)

### Task 2 Implementation Summary

**What was done:**

1. **Created new directories:**
   - `data/datasets/` — empty, ready for Task 3 to populate with built pkl files
   - `data/raw/` — contains all raw source data
   - `data/_deprecated/` — recovery folder for stale files (user requested instead of deletion)

2. **Moved raw source folders** (using `git mv` for tracked files, `mv` for untracked):
   - `data/TimebankNT` → `data/raw/TimebankNT` (git-tracked)
   - `data/MATRES` → `data/raw/MATRES` (untracked)
   - `data/tempeval_3` → `data/raw/tempeval_3` (untracked)
   - `data/timebanck_corrected` → `data/raw/timebanck_corrected` (untracked)
   - `data/narrative_time` → `data/raw/narrative_time` (git-tracked)

3. **Moved stale pkl files to `data/_deprecated/`** (instead of deleting, for recovery):
   - `a1_documents_with_nt.pkl`
   - `timebankNT_combined.pkl`
   - `timebankNT_docs_clean.pkl`
   - `timebankNT_start_point_docs_cleaned.pkl`
   - `timebankNT_start_point_docs_cleaned_2.pkl`

4. **Updated code references** to reflect new paths:
   - `src/tre/utils/data_utils.py` — default path: `data/raw/TimebankNT/timebankNT_docs.pkl`
   - `scripts/metadata_analysis.py` — path → `data/_deprecated/...`
   - `experiments/smoke_test_difficulty.py` — path → `data/_deprecated/...`
   - `scripts/prepare_documents_with_nt.py` — all 4 paths updated to `data/raw/...`, sys.path updated for imports
   - `dashboard/sync_dashboard.py` — dataset dirs → `data/_deprecated/`
   - `data/construct_combined_dataset.py` — source dirs → `data/raw/...`, output → `data/datasets/`

**Not updated (deferred):**
   - `experiments/run_experiments.ipynb` — notebook cells with hardcoded paths (user deferred)
   - `CLAUDE.md` — project structure docs (planned for Task 4)

**Final `data/` structure:**
```
data/
├── _deprecated/          # Recovery folder for stale pkls
├── datasets/             # Empty — Task 3 will populate
├── guidelines/           # Unchanged (stays at top level)
├── raw/                  # All raw source data
│   ├── MATRES/
│   ├── TimebankNT/
│   ├── narrative_time/
│   ├── tempeval_3/
│   └── timebanck_corrected/
└── construct_combined_dataset.py
```

## 3. Construction script

- [x] 3.1 Create `data/construct_datasets.py` with reused enrichment logic from `data/construct_combined_dataset.py` (`parse_timebank_tml()`, `enrich_document_with_metadata()`, `print_metadata_statistics()`)
- [x] 3.2 Implement `build_timebankNT(start_point)`:
  - Parse from `raw/TimebankNT/nt_converted_to_tml/a1_cleaned/` (full interval) or `a1_start_point_cleaned/` (start point)
  - Enrich with `raw/timebanck_corrected/` metadata
  - Load NT annotations from `raw/TimebankNT/nt_metadata_a1.json`
- [x] 3.3 Implement `build_timebank_dense(start_point)`:
  - Use `tieval.datasets.read('timebank_dense')`
  - Convert via `Document(tieval_doc=..., start_point=start_point)`
  - Enrich with `raw/timebanck_corrected/` metadata
- [x] 3.4 Implement `build_timebank_corrected(start_point)`:
  - Parse directly from `raw/timebanck_corrected/*.tml` via `Document(html_path=...)`
  - No enrichment needed (metadata already in files)
- [x] 3.5 Implement `build_matres(matres_file, tempeval_dir, timebank_metadata)`:
  - Parse MATRES annotation file → per-doc annotation lists
  - Parse TempEval3 TML for structure + eiid mapping
  - Create TLinks from MATRES pairs
  - Enrich with timebanck_corrected metadata (for timebank split only)
- [x] 3.6 Implement `main()` that builds all 8 pkls and prints statistics
- [x] 3.7 Delete `data/construct_combined_dataset.py` (logic moved to construct_datasets.py)
- [x] 3.8 Fix tieval entity/TLink identity mismatch in `Document(tieval_doc=...)`:
   - Ensure TLink endpoints use canonical entity objects from `self.entities`
   - Prevent closure KeyErrors in TimeBank-Dense construction
- [x] 3.9 Fix `TLink` ID generation for non-`Relations` inputs:
   - In `src/tre/domain/entities.py`, generate ID using normalized `self.relation`
   - Prevent `'TemporalRelation'/'str' object has no attribute 'name'` failures in tieval-based construction
- [x] 3.10 Fix MATRES eiid→Event mapping:
   - TempEval3 MAKEINSTANCE uses `eid` attribute, not `eventID`
   - Changed to `mi.attrib.get("eventID") or mi.attrib.get("eid")` in `build_matres()`

### Task 3 Implementation Summary

**File created: `data/construct_datasets.py`**

Script builds all 8 dataset pkls from raw sources. Key functions:
- `build_timebankNT(start_point)` — parses NT TMLs, enriches with timebanck_corrected metadata, loads NT annotations
- `build_timebank_dense(start_point)` — uses tieval, enriches with metadata
- `build_timebank_corrected(start_point)` — parses timebanck_corrected TMLs directly (metadata already in files)
- `build_matres(matres_file, tempeval_dir, timebank_metadata)` — parses MATRES annotations, builds eiid→Event mapping from MAKEINSTANCE XML, creates TLinks
- `main(skip)` — builds all datasets, supports `--skip` flag for selective rebuilds

**Key fixes applied:**
- MATRES eiid mapping: `eventID` → `eventID or eid` (TempEval3 attribute name difference)
- tieval entity identity: canonical entity lookup prevents duplicate objects in closure
- TLink ID generation: normalized `self.relation` for non-Relations enum inputs

---

## 4. Downstream updates

- [x] 4.1 Update `src/tre/utils/data_utils.py` `load_dataset()` default path to `"data/datasets/timebankNT_start_point.pkl"`
- [x] 4.2 Update `CLAUDE.md` project structure, data loading section, and dataset descriptions

## 5. Build and verify

- [x] 5.1 Run `python data/construct_datasets.py` — build all 8 pkls
- [x] 5.2 Verify document counts: timebankNT (35), timebankNT_start_point (36), timebank_dense (36/36), timebank_corrected (183/183), matres_timebank (182), matres_platinum (20)
- [x] 5.3 Verify full-interval pkls have INCLUDES/IS_INCLUDED relations
- [x] 5.4 Verify start-point pkls have no INCLUDES/IS_INCLUDED relations
- [x] 5.5 Verify enrichment: events have class_, tense, pos on timebank_dense and matres_timebank docs (100% coverage)
- [x] 5.6 Verify marked_text is generated correctly (all docs have marked_text)
- [x] 5.7 Verify closures are computed for all datasets

### Task 5 Verification Summary

| Dataset | Docs | TLinks | Closure TLinks | Enrichment |
|---------|------|--------|----------------|------------|
| timebankNT | 35 | 206,732 | 206,732 | class/tense/pos: 100% |
| timebankNT_start_point | 36 | 207,238 | 207,238 | class/tense/pos: 100% |
| timebank_dense | 36 | 12,715 | 207,238 | class/tense/pos: 100% |
| timebank_dense_start_point | 36 | 12,715 | 207,238 | class/tense/pos: 100% |
| timebank_corrected | 183 | 7,057 | 976,336 | metadata from TML files |
| timebank_corrected_start_point | 183 | 7,057 | 976,336 | metadata from TML files |
| matres_timebank | 182 | 6,332 | 690,662 | class/tense/pos: 100% |
| matres_platinum | 20 | 837 | 47,640 | class: 100%, tense/pos: 0% (2013 news, not in TimeBank) |
