# Tasks: Add Entities Matrix to Isolated Experiments Deep Dive Pages

## 1. Entities Matrix Component
- [x] 1.1 Analyze the existing RelationMatrix component for reusability
- [x] 1.2 Create IsolatedEntitiesMatrix component
  - Display entities as rows/columns (sorted by document order)
  - Color cells based on gold pair relation (purple=Known, blue=UNKNOWN, gray=No data)
  - Support cell click to select entity
  - Entity legend shows isolation status (TP/TN/FP/FN colors)
  - Maps entity IDs to eiid format for tlink lookup
- [x] 1.3 Add the matrix to DocumentDeepDive.jsx isolated mode section
- [x] 1.4 Integrate with existing entity selection state

## 2. NT Branch Display in Entity List
- [x] 2.1 Add NT Branch column to entity predictions table
- [x] 2.2 Create NtBranchBadge component (if not already exists)
- [x] 2.3 Display branch info with appropriate styling
- [x] 2.4 Handle empty/null branch values gracefully

## 3. Testing & Polish
- [x] 3.1 Test with isolation experiment data (DeepSeek V3.2_iso_1d566218)
- [ ] 3.2 Verify NT type and branch display correctly
- [x] 3.3 Ensure entity selection syncs between matrix and table
- [ ] 3.4 Check responsive layout on different screen sizes

## 4. Documentation
- [ ] 4.1 Update component documentation if applicable
