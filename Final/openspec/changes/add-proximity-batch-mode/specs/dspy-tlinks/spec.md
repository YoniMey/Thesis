## ADDED Requirements

### Requirement: Batch Mode Configuration for IterativeTLinkExtractor

The `IterativeTLinkExtractor` class SHALL accept a `batch_mode` parameter to control how entity pairs are selected for each prediction batch.

- The `batch_mode` parameter SHALL be passed to the constructor
- Valid values SHALL be `"connectivity"` (default) and `"proximity"`
- The extractor SHALL pass this mode to `TlinkClosure.get_next_batch()` during iteration

#### Scenario: Default batch mode is connectivity

- **WHEN** `IterativeTLinkExtractor()` is instantiated without a `batch_mode` parameter
- **THEN** the extractor SHALL use `"connectivity"` mode for batch selection

#### Scenario: Proximity batch mode configuration

- **GIVEN** an `IterativeTLinkExtractor` instantiated with `batch_mode="proximity"`
- **WHEN** `forward()` is called and `get_next_batch()` is invoked internally
- **THEN** the extractor SHALL pass `mode="proximity"` to `get_next_batch()`

#### Scenario: Batch mode propagation through extraction loop

- **GIVEN** an `IterativeTLinkExtractor` with `batch_mode="proximity"`
- **WHEN** multiple batches are processed in the extraction loop
- **THEN** each call to `get_next_batch()` SHALL use the configured proximity mode
