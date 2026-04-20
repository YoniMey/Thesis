# Change: Reorganize data folder and build final dataset PKLs

## Why
The `data/` folder has 4 stale TimebankNT pickle variants with unclear lineage, raw source files scattered at the top level, and no pre-built Document objects for TimeBank-Dense, TimeBank-Corrected, or MATRES datasets. Experiments currently rely on a single hard-coded pickle path. We need a clean, reproducible structure with one authoritative pkl per dataset/mode combination.

## What Changes
1. **Reorganize `data/`**: move raw sources into `data/raw/`, final pkls into `data/datasets/`
2. **Fix parser bug**: `_parse_timexs()` and `_parse_events()` crash on TempEval3 TML files when DCT TIMEX3 outside `<TEXT>` has no offsets attribute
2b. **DCT text injection**: When DCT has no offsets (outside `<TEXT>`), prepend a DCT descriptor line to the document text so the DCT is visible in `marked_text` and has valid offsets for prediction and closure
3. **New construction script** (`data/construct_datasets.py`): builds 8 pkl files from raw sources
4. **Add 4 new datasets** as Document objects:
   - TimeBank-Dense (36 docs, full interval + start point) — via tieval, enriched with timebanck_corrected metadata
   - TimeBank-Corrected (183 docs, full interval + start point) — parsed directly from timebanck_corrected TMLs
   - MATRES-TimeBank (182 docs, start point only) — from MATRES annotations + TempEval3 source documents, enriched with timebanck_corrected metadata
   - MATRES-Platinum (20 docs, start point only) — from MATRES annotations + TempEval3 source documents
5. **Rebuild TimebankNT** from cleaned NT TMLs (`a1_cleaned/` for full interval, `a1_start_point_cleaned/` for start point), enriched with timebanck_corrected metadata and NT annotations
6. **Update `data_utils.py`** default dataset path
7. **Delete stale files**: 4 old pkl variants, `a1_documents_with_nt.pkl`, old `construct_combined_dataset.py`

## Impact
- Affected specs: `timeml-parser` (new), `dataset-construction` (new)
- Affected code:
  - `src/tre/domain/parser.py` — fix null-check in `_parse_timexs()` and `_parse_events()`
  - `src/tre/domain/document.py` — inject DCT into text body when offsets are missing
  - `data/construct_datasets.py` — **new** construction script
  - `src/tre/utils/data_utils.py` — update default path
  - `CLAUDE.md` — update project structure and data documentation
- Backward compatibility: existing experiment code continues to work; `load_dataset()` default path changes but accepts explicit paths
- No breaking changes to domain model or extraction pipeline
