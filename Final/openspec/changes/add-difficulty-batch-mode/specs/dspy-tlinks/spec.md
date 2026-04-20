## MODIFIED Requirements

### Requirement: Batch Mode Configuration for IterativeTLinkExtractor

The `IterativeTLinkExtractor` class SHALL accept a `batch_mode` parameter to control how entity pairs are selected for each prediction batch.

- The `batch_mode` parameter SHALL be passed to the constructor
- Valid values SHALL be `"connectivity"` (default), `"proximity"`, and `"difficulty"`
- The extractor SHALL pass this mode to `TlinkClosure.get_next_batch()` during iteration
- When `batch_mode="difficulty"`, the constructor SHALL also accept `difficulty_model` (a `CombinedDifficultyModel`), `difficulty_embedder` (an `EntityEmbedder`), and `difficulty_features` (a list of feature names)
- When `batch_mode="difficulty"`, `forward()` SHALL accept a `document` parameter and precompute difficulty scores for all entity pairs before the extraction loop
- Precomputation SHALL use batched inference: precompute all entity embeddings first, then extract structural features and run the model in a single batched forward pass
- The precomputed scores dict SHALL be passed to every `get_next_batch()` call in the extraction loop

#### Scenario: Default batch mode is connectivity

- **WHEN** `IterativeTLinkExtractor()` is instantiated without a `batch_mode` parameter
- **THEN** the extractor SHALL use `"connectivity"` mode for batch selection

#### Scenario: Proximity batch mode configuration

- **GIVEN** an `IterativeTLinkExtractor` instantiated with `batch_mode="proximity"`
- **WHEN** `forward()` is called and `get_next_batch()` is invoked internally
- **THEN** the extractor SHALL pass `mode="proximity"` to `get_next_batch()`

#### Scenario: Difficulty batch mode precomputes scores

- **GIVEN** an `IterativeTLinkExtractor` with `batch_mode="difficulty"`, a difficulty_model, difficulty_embedder, and difficulty_features
- **WHEN** `forward(document=doc)` is called
- **THEN** the extractor SHALL precompute difficulty scores for all entity pairs once
- **AND** pass the scores dict to every `get_next_batch()` call

#### Scenario: Difficulty mode without required parameters raises error

- **GIVEN** an `IterativeTLinkExtractor` with `batch_mode="difficulty"` but no difficulty_model
- **WHEN** `forward()` is called
- **THEN** a ValueError SHALL be raised

#### Scenario: Batch mode propagation through extraction loop

- **GIVEN** an `IterativeTLinkExtractor` with any batch_mode
- **WHEN** multiple batches are processed in the extraction loop
- **THEN** each call to `get_next_batch()` SHALL use the configured mode
