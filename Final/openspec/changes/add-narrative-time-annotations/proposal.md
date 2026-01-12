# Change: Add NarrativeTime Annotations Integration

## Why
The current pipeline converts NarrativeTime (NT) format annotations to TimeML format, but discards valuable NT-specific metadata (event type/boundedness, branch information) during this conversion. This metadata is useful for temporal relation analysis and should be preserved at the document level for analysis and visualization.

## What Changes
- **Extend Document class** to store NT annotations (`nt_annotations` dict mapping entity IDs to their NT metadata: `nt_type`, `branch`, `time`, `factuality`)
- **Create new data preparation script** that:
  1. Converts NT format to TimeML (using existing `nt2tml.py`)
  2. Parses TimeML to Document objects
  3. Merges NT metadata into Document's `nt_annotations` field
  4. Saves documents list to pickle file
- **Update sync_dashboard.py** to include NT annotations in the exported JSON
- **Enhance dashboard UI** to display NT type (bounded/unbounded) and branch information in entity lists

## Impact
- Affected specs: domain (document)
- Affected code:
  - `src/tre/domain/document.py` - Add `nt_annotations` field
  - New script: `scripts/prepare_documents_with_nt.py` - Combined NT->TimeML->Document pipeline
  - `dashboard/sync_dashboard.py` - Export NT fields per entity
  - `dashboard/src/pages/DatasetDeepDive.jsx` - Display NT info in entity lists
