## ADDED Requirements

### Requirement: TempEval3 Format Compatibility

The TimeML parser SHALL correctly parse TempEval3 TBAQ-cleaned TML files, which have a `<TEXT>` wrapper with inline entity offsets and a DCT `<TIMEX3>` element outside `<TEXT>` without offsets.

- `_parse_events()` SHALL NOT crash when `entity_offsets` is `None` and `offsets_str` is also `None`
- `_parse_timexs()` SHALL NOT crash when `entity_offsets` is `None` and `offsets_str` is also `None`
- Entities without explicit offsets (e.g., DCT) SHALL be created with `offsets=None`

#### Scenario: Parse TempEval3 file with DCT outside TEXT

- **GIVEN** a TempEval3 TML file with `<TIMEX3 tid="t0" functionInDocument="CREATION_TIME">` outside the `<TEXT>` element and no `offsets` attribute
- **WHEN** the file is parsed via `from_timeml_file()`
- **THEN** the DCT Timex SHALL be created with `is_dct=True` and `offsets=None`
- **AND** all events inside `<TEXT>` SHALL have valid offsets parsed from their `offsets` attributes
- **AND** no `AttributeError` SHALL be raised

#### Scenario: Parse TempEval3 file into Document

- **GIVEN** a TempEval3 TML file (e.g., `ABC19980120.1830.0957.tml`)
- **WHEN** `Document(html_path=file_path, start_point=True, create_closure=True)` is called
- **THEN** the Document SHALL have `marked_text` with entity markers
- **AND** `tlink_closure` SHALL be computed successfully
- **AND** events SHALL have MAKEINSTANCE metadata (tense, aspect, polarity, pos)
