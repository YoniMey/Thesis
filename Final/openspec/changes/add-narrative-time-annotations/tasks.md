# Tasks: Add NarrativeTime Annotations Integration

## 1. Domain Layer Updates
- [x] 1.1 Add `nt_annotations` field to Document class in `src/tre/domain/document.py`
- [x] 1.2 Add method to set/get NT annotations for entities by ID
- [x] 1.3 Update Document `to_dict()` method to include NT annotations (if exists)

## 2. Data Preparation Script
- [x] 2.1 Create `scripts/prepare_documents_with_nt.py` script
- [x] 2.2 Implement NT format loading (using existing `conversion_utils.get_annotations`)
- [x] 2.3 Implement NT to TimeML conversion (using existing `nt2tml.py`)
- [x] 2.4 Implement TimeML to Document parsing
- [x] 2.5 Implement NT metadata merging into Document objects
- [x] 2.6 Save documents with NT annotations to pickle file
- [x] 2.7 Test script with TimebankNT dataset

## 3. Dashboard Data Sync
- [x] 3.1 Update `sync_dashboard.py` to extract `nt_annotations` from documents
- [x] 3.2 Include NT fields (nt_type, branch) in per-entity JSON export
- [x] 3.3 Test data sync with updated pickle files

## 4. Dashboard UI Updates
- [x] 4.1 Update `DatasetDeepDive.jsx` to display NT type in entity list items
- [x] 4.2 Display branch information for entities with non-empty branch
- [x] 4.3 Add visual indicators for bounded vs unbounded events
- [x] 4.4 Test dashboard rendering with NT-enriched data

## 5. Documentation & Cleanup
- [ ] 5.1 Update CLAUDE.md with new script and data flow documentation
- [ ] 5.2 Run full pipeline end-to-end and verify results
