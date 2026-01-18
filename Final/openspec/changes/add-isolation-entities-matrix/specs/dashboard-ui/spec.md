# Dashboard UI Layer - Isolated Experiments Enhancements

## ADDED Requirements

### Requirement: Entities Matrix Visualization for Isolated Experiments
The isolated experiments deep dive page SHALL provide an entities matrix visualization that displays a grid of entity-entity relationships.

#### Scenario: Entities matrix display
- **WHEN** viewing an isolated experiment document deep dive
- **THEN** the page SHALL display a matrix with entities as both rows and columns
- **AND** each cell SHALL be color-coded based on entity pair predictions status

#### Scenario: Entity status coloring
- **WHEN** displaying the entities matrix
- **THEN** cells SHALL use distinct colors for different statuses:
  - Green for True Positive (TP) entities
  - Blue for True Negative (TN) entities
  - Orange for False Positive (FP) entities
  - Red for False Negative (FN) entities
- **AND** diagonal cells SHALL be styled distinctly (self-relation)

#### Scenario: Matrix cell interaction
- **WHEN** a user clicks on a matrix cell
- **THEN** the corresponding entity (or entity pair) SHALL be selected
- **AND** the selection SHALL sync with the entity predictions table

#### Scenario: Matrix header NT badges
- **WHEN** displaying entity row/column headers in the matrix
- **THEN** each entity label SHALL include an NT type badge (B/U) when available
- **AND** the badge SHALL use the same styling as in other parts of the dashboard

### Requirement: NT Branch Display in Entity List
The entity predictions table in isolated experiments SHALL display NT branch metadata for each entity.

#### Scenario: Branch column display
- **WHEN** viewing the entity predictions table
- **THEN** a "Branch" column SHALL be visible after the NT Type column
- **AND** the column SHALL display the `ntBranch` value for each entity

#### Scenario: Branch badge styling
- **WHEN** an entity has a non-empty ntBranch value
- **THEN** it SHALL be displayed with a branch icon (⑂) and distinct styling
- **AND** empty or null branch values SHALL display as a dash or be omitted

## MODIFIED Requirements

### Requirement: Isolated Mode Layout Enhancement
The isolated experiments DocumentDeepDive page layout SHALL be extended to include the entities matrix.

#### Scenario: Layout with entities matrix
- **WHEN** viewing an isolated experiment document
- **THEN** the page SHALL display:
  1. Row 1: Text Viewer (left) and Entity Predictions Table (right)
  2. Row 2: Entities Matrix (full width)
  3. Row 3: Isolation Analytics (Confusion Matrix, Status Summary)
- **AND** the matrix SHALL be placed between the entity table and analytics sections
