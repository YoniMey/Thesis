# Change: Add Entities Matrix to Isolated Experiments Deep Dive Pages

## Why
The isolated experiments deep dive pages currently show entity predictions in a table format, but lack a visual matrix representation that would help analyze entity relationships and patterns. The closure experiments deep dive pages already have a RelationMatrix component that shows entity-to-entity relations. Additionally, the entity list in isolated experiments doesn't display the NT branch information which is valuable metadata for understanding temporal narrative structure.

## What Changes
- **Add EntitiesMatrix component** to the isolated experiments DocumentDeepDive page, similar to the RelationMatrix used in closure/pairs experiments
- **Extend entity predictions table** to show NT branch metadata (`ntBranch` field) alongside the existing NT type information
- **Reuse/adapt RelationMatrix component** or create a specialized EntitiesMatrix for the isolated mode that visualizes entity pairs and their predictions

## Impact
- Affected specs: dashboard-ui
- Affected code:
  - `dashboard/src/pages/DocumentDeepDive.jsx` - Add entities matrix for isolated mode
  - `dashboard/src/components/ui/RelationMatrix.jsx` - Possibly extend or create variant for isolated mode
  - May need minor adjustments to entity predictions table to show branch info
