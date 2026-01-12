# Domain Layer - NarrativeTime Annotations

## ADDED Requirements

### Requirement: Document NarrativeTime Annotations Storage
The Document class SHALL provide an `nt_annotations` field that stores NarrativeTime-specific metadata for entities, keyed by entity ID (eiid or tid).

#### Scenario: Document with NT annotations
- **WHEN** a Document is created with NT annotations data
- **THEN** the `nt_annotations` field contains a dictionary mapping entity IDs to their NT metadata

#### Scenario: NT annotation structure
- **WHEN** accessing an entity's NT annotation
- **THEN** the annotation dictionary contains: `nt_type` (event type code like "[B]", "[U}", etc.), `branch` (branch identifier string), `time` (temporal location), and `factuality` (factuality marker)

### Requirement: NT Annotations Access Methods
The Document class SHALL provide methods to access NT annotations for specific entities.

#### Scenario: Get NT annotation for entity
- **WHEN** calling `get_nt_annotation(entity_id)` with a valid entity ID
- **THEN** the method returns the NT annotation dict for that entity, or None if not found

#### Scenario: Check if entity has NT annotation
- **WHEN** an entity ID exists in `nt_annotations`
- **THEN** the annotation data is accessible and contains the required NT fields
