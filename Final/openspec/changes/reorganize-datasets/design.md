## Context

The project uses multiple temporal relation datasets, each with different annotation schemes:

| Dataset | Docs | Source | Annotations | Modes |
|---------|------|--------|-------------|-------|
| TimebankNT | 36 | NarrativeTime-converted TML + TimeBank metadata | Dense pairwise (all entity types, NT metadata) | Full interval + Start point |
| TimeBank-Dense | 36 | tieval library (TimeBank 1.2 base) | Dense pairwise (event-event, event-timex) | Full interval + Start point |
| TimeBank-Corrected | 183 | timebanck_corrected/ TML files | Original TimeBank with corrections (sparse) | Full interval + Start point |
| MATRES-TimeBank | 182 | TempEval3 TML + MATRES timebank.txt | Verb-verb start-point relations only | Start point only |
| MATRES-Platinum | 20 | TempEval3 TML + MATRES platinum.txt | Verb-verb start-point relations only | Start point only |

Key relationships:
- TimebankNT, TimeBank-Dense, and TimeBank-Corrected all share the same 36 core documents (TBDense subset). TimeBank-Corrected has 147 additional docs.
- MATRES-TimeBank covers 182 of 183 TimeBank-Corrected docs. All 182 are in timebanck_corrected.
- All MATRES docs have corresponding TempEval3 TML files (275 total).
- TempEval3 eiids (`ei415`) match MATRES bare numeric eiids (`415`), but differ from NT-renumbered eiids (`ei77`).

## Goals / Non-Goals

**Goals:**
- One reproducible script to build all datasets from raw sources
- Clean folder separation: raw sources vs final pkls
- Metadata enrichment from timebanck_corrected for all applicable datasets
- Both full-interval and start-point pkl variants where annotations support it

**Non-Goals:**
- Changing the Document class or TlinkClosure interface (except DCT text injection in `__init__`)
- Adding new relation types or annotation schemes
- Modifying the experiment pipeline (beyond updating default paths)

## Decisions

### Parser fix strategy
- **Decision**: Add `elif entity_offsets is not None:` guard in `_parse_events()` and `_parse_timexs()`
- **Why**: Minimal fix. The DCT TIMEX3 in TempEval3 sits outside `<TEXT>` with no offsets — the parser correctly allows `offsets=None`.

### DCT text injection
- **Decision**: In `Document.__init__()`, if DCT has `offsets=None`, prepend `"Document Creation Time: {dct.text}\n"` to `self.text` and set DCT offsets to the span of the date string within that prefix. Shift all existing entity offsets by the prefix length.
- **Why**: The LLM prediction pipeline sends `marked_text` + entity pairs to the model. If the DCT has no offsets, it's absent from `marked_text` and the model can't identify it when predicting DCT-involved pairs. The NT format already embeds DCT in the text body — this makes all formats consistent. Also fixes `_get_text_position()` in closure which assumed non-None offsets.

### TimeBank-Corrected parsing
- **Decision**: Parse timebanck_corrected files directly with `Document(html_path=...)`
- **Why**: Verified that `_is_timebank_format()` returns False for these files (no `<TEXT>` wrapper), routing to `_parse_nt_format()` which correctly extracts text, calculates offsets, and parses all entities/instances/tlinks. No TempEval3 dependency needed. Metadata (class_, tense, pos, etc.) is already in the MAKEINSTANCE tags.
- **Alternative considered**: Parse TempEval3 for structure + overlay corrected TLinks. Rejected because it adds unnecessary complexity.

### MATRES construction
- **Decision**: Parse TempEval3 TML for document structure, overlay MATRES annotations as TLinks
- **Why**: MATRES only provides `(docid, verb1, verb2, eiid1, eiid2, relation)` — no document text or entity offsets. TempEval3 files have the full structure with original eiids that match MATRES.
- **Enrichment**: Apply timebanck_corrected metadata enrichment for MATRES-TimeBank (all 182 docs are in timebanck_corrected). MATRES-Platinum (2013 news docs) has no timebanck_corrected coverage.

### Relation mapping (MATRES → Relations enum)
- BEFORE → `Relations.BEFORE`
- AFTER → `Relations.AFTER`
- EQUAL → `Relations.SIMULTANEOUS`
- VAGUE → `Relations.UNKNOWN_START_POINT`

### TimebankNT source selection
- **Decision**: Use `a1_cleaned/` (35 docs) for full-interval, `a1_start_point_cleaned/` (36 docs) for start-point
- **Why**: These are the most recent cleaned versions. `a1_cleaned/` has 35 docs (excludes problematic `ed980111.1130.0089`). The start-point variant includes it (36 docs) because the issue may only affect full-interval closure.

### Storage format
- **Decision**: `Dict[str, Document]` keyed by document name, serialized with pickle
- **Why**: Matches existing `load_dataset()` return type and usage patterns

## Risks / Trade-offs

- **Risk**: tieval `read('timebank_dense')` has known bugs (MATRES reader failed earlier with KeyError). **Mitigation**: TimeBank-Dense reader is separate from MATRES reader; if it fails, fall back to `read('timebank_1.2')` and manually overlay Dense annotations.
- **Risk**: Closure computation for 183 timebank_corrected docs is slow. **Mitigation**: One-time build; script can be run overnight.
- **Risk**: 2 MATRES docs have name mismatches (`nyt_20130321_sarcozy` vs `sarkozy`, `APW20000107.0088` not in TempEval3). **Mitigation**: Handle typo mapping in code; skip truly missing docs with warning.

## Open Questions

- None — all explored and verified.
