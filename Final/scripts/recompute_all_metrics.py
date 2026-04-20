import sys
import os
import pickle
import shutil
from pathlib import Path
from datetime import datetime
import json

# Add current directory to path to allow imports
# current_dir = Path(__file__).parent.absolute()
# sys.path.append(str(current_dir))

try:
    from tre.extraction.results import calculate_documents_difficulty, IsolatedExperimentResults
    from experiments.experiments_utils import load_nt_types_from_jsonl
except ImportError as e:
    print(f"Import Error: {e}")
    print("Ensure you are running this script from the correct environment.")
    sys.exit(1)

# Configuration - Base directory for results
BASE_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/Final")

# Result directories and their corresponding modes for to_json()
# Format: (directory_path, json_mode)
RESULT_SOURCES = [
    (BASE_DIR / "results" / "tlinks_closure_experiments", "start_point_closure"),
    (BASE_DIR / "results" / "pairs_batch_experiments", "start_point_pairs"),
    (BASE_DIR / "results" / "isolation_experiments", "isolated"),
    (BASE_DIR / "experiments" / "results" / "exp4_baseline_pairs", "start_point_pairs"),
]

# List of documents to exclude from metrics recomputation
DOCS_TO_EXCLUDE = [
    "ed980111.1130.0089",
]

# Path substrings that flag a run as only_known_pairs=True (e.g. MATRES).
# Gold-UNKNOWN pairs are dropped before any metric or confusion matrix is computed.
ONLY_KNOWN_PAIRS_PATH_MARKERS = ["matres"]


def _path_marks_only_known_pairs(pkl_path: Path) -> bool:
    """True if any path segment contains an only-known-pairs marker."""
    path_str = str(pkl_path).lower()
    return any(marker in path_str for marker in ONLY_KNOWN_PAIRS_PATH_MARKERS)


def _apply_only_known_pairs_to_experiment(res, only_known_pairs: bool):
    """Stamp the flag on an ExperimentResults + every DocumentResult, and
    re-filter gold_tlinks in place. Safe for cached pickles that predate the
    flag — self.gold_tlinks is used as the source so filtering is idempotent
    (applying True twice is a no-op; True→False can only be recovered from a
    fresh experiment run, not from an already-filtered cache)."""
    res.only_known_pairs = only_known_pairs
    for doc_res in getattr(res, "doc_results", {}).values():
        doc_res.set_only_known_pairs(only_known_pairs)

def backup_results_folder():
    """
    Backup the existing results folder to results_old before overwriting.
    If results_old already exists, append timestamp to avoid overwriting backups.
    """
    results_dir = BASE_DIR / "results"
    if not results_dir.exists():
        print("[SKIP] No results folder to backup")
        return True

    # Determine backup folder name
    results_old_dir = BASE_DIR / "results_old"

    if results_old_dir.exists():
        # Skip re-backup: existing results_old already protects against data loss,
        # and timestamped alternatives push nested paths past Windows MAX_PATH.
        print(f"[SKIP] Backup already exists: {results_old_dir.name}")
        return True

    try:
        print(f"\n{'='*60}")
        print(f"BACKUP: Copying results -> {results_old_dir.name}")
        print("=" * 60)
        shutil.copytree(results_dir, results_old_dir)
        print(f"[OK] Backup created: {results_old_dir}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to backup results folder: {e}")
        return False

def add_nt_types_to_isolation_result(res, nt_types_by_doc):
    """
    Add nt_type field to all entity_predictions in an isolation experiment result.

    Uses offset-based matching since event IDs from load_nt_types_from_jsonl
    don't match the event numbers in isolation results.

    Args:
        res: IsolatedExperimentResults object
        nt_types_by_doc: Dict mapping doc_id -> {offset_tuple: (eid, nt_type_name)}
    """
    print(f"  Adding NT types to entity predictions...")

    total_events = 0
    total_matched = 0

    for doc_name, doc_res in res.doc_results.items():
        if not hasattr(doc_res, 'entity_predictions') or not doc_res.entity_predictions:
            continue

        # Get NT types mapping for this document
        doc_offset_mapping = nt_types_by_doc.get(doc_name, {})

        if not doc_offset_mapping:
            print(f"    Warning: No NT types found for document {doc_name}")
            continue

        # Debug: print first few mappings for first document
        if total_events == 0:
            print(f"    Debug: Sample offset mappings for {doc_name}:")
            for i, (offset, (eid, nt_type)) in enumerate(list(doc_offset_mapping.items())[:3]):
                print(f"      offset={offset} eid={eid} -> nt_type={nt_type}")

        # Update each entity prediction with nt_type
        for entity_id, entity_pred in doc_res.entity_predictions.items():
            # Check if nt_type already exists
            if 'nt_type' in entity_pred and entity_pred['nt_type'] is not None:
                continue

            # Add nt_type for events
            nt_type = None
            if entity_pred.get('entity_type') == 'Event':
                total_events += 1

                # Match by offset
                offsets = entity_pred.get('offsets', [])
                if len(offsets) == 2:
                    offset_tuple = (offsets[0], offsets[1])
                    if offset_tuple in doc_offset_mapping:
                        eid, nt_type = doc_offset_mapping[offset_tuple]
                        if nt_type:
                            total_matched += 1

            entity_pred['nt_type'] = nt_type

    print(f"  NT types added: {total_matched}/{total_events} events matched")

def process_pickle(pkl_path, json_mode, output_dir=None, nt_types_by_doc=None):
    """
    Process a single pickle file:
    1. Load the experiment result
    2. For isolation experiments: add nt_type to entity_predictions
    3. Recompute all metrics (including global view data for Data Source filter)
    4. Calculate document difficulty (for non-isolation experiments)
    5. Save updated pickle and JSON

    Args:
        pkl_path: Path to the pickle file
        json_mode: Mode to pass to to_json() - one of: closure, pairs, start_point_closure, start_point_pairs, isolated
        output_dir: Directory to save output files (defaults to same directory as pickle)
        nt_types_by_doc: Dict mapping doc_name -> {(start, end): (eid, nt_type)} (only needed for isolation experiments)
    """
    # Use same directory as pickle if no output_dir specified
    save_dir = output_dir or pkl_path.parent

    try:
        print(f"\nProcessing {pkl_path.name}...")

        # 1. Load pickle
        with open(pkl_path, 'rb') as f:
            res = pickle.load(f)

        # Set save directory
        res.save_dir_path = str(save_dir)

        # Check if this is an isolation experiment
        is_isolation = isinstance(res, IsolatedExperimentResults) or json_mode == "isolated"

        # 2. For isolation experiments, add nt_types to entity_predictions
        if is_isolation and nt_types_by_doc:
            add_nt_types_to_isolation_result(res, nt_types_by_doc)

        # 3. Remove excluded documents (only for non-isolation experiments)
        if not is_isolation and DOCS_TO_EXCLUDE:
            original_count = len(res.doc_results)
            res.doc_results = {
                name: doc_res
                for name, doc_res in res.doc_results.items()
                if name not in DOCS_TO_EXCLUDE
            }
            removed_count = original_count - len(res.doc_results)
            if removed_count > 0:
                print(f"  Excluded {removed_count} documents defined in DOCS_TO_EXCLUDE.")

        # 3b. Apply only_known_pairs filter for runs flagged by path (e.g. MATRES).
        # Must happen before compute_all so every downstream metric, per-view
        # subset, and confusion matrix is derived from the filtered gold set.
        if not is_isolation:
            existing_flag = bool(getattr(res, "only_known_pairs", False))
            path_flag = _path_marks_only_known_pairs(pkl_path)
            target_flag = existing_flag or path_flag
            if target_flag != existing_flag:
                print(f"  Applying only_known_pairs=True (path match: {path_flag})")
            _apply_only_known_pairs_to_experiment(res, target_flag)

        # 4. Recompute metrics for each document
        print(f"  Recomputing document metrics...")
        for doc_name, doc_res in res.doc_results.items():
            doc_res.compute_all()

        # 5. Recompute experiment-level metrics (includes _compute_global_view_data)
        print(f"  Recomputing experiment metrics (including global view data)...")
        res.compute_all()

        # 6. Calculate document difficulty (only for non-isolation experiments)
        if not is_isolation:
            print(f"  Calculating document difficulty...")
            calculate_documents_difficulty(res)

        # 7. Save Pickle
        print(f"  Saving pickle to {save_dir}...")
        res.save_result_object()

        # 8. Save JSON with correct mode
        print(f"  Saving JSON (mode={json_mode})...")
        res.to_json(save=True, mode=json_mode)

        print(f"  [OK] Updated {pkl_path.name}")
        return True

    except Exception as e:
        print(f"  [ERROR] Failed {pkl_path.name}: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("=" * 60)
    print("Recomputing All Experiment Metrics")
    print("This will regenerate JSON files with global view data")
    print("for the Data Source filter in the dashboard.")
    print("=" * 60)

    # First, backup the results folder
    if not backup_results_folder():
        print("\n[ABORT] Backup failed. Stopping to prevent data loss.")
        print("Please manually backup your results folder and try again.")
        sys.exit(1)

    # Load NT types once for all isolation experiments
    print(f"\n{'='*60}")
    print("Loading NT types from JSONL files...")
    print("=" * 60)
    nt_types_by_doc = {}  # Maps doc_name -> {(start, end): (eid, nt_type)}

    try:
        nt_format_dir = BASE_DIR / "data" / "TimebankNT" / "nt_format"

        # Find all JSONL files
        jsonl_files = list(nt_format_dir.glob("*_tml.jsonl"))

        if not jsonl_files:
            print(f"[WARNING] No *_tml.jsonl files found in {nt_format_dir}")
            jsonl_files = list(nt_format_dir.glob("*.jsonl"))

        print(f"Found {len(jsonl_files)} JSONL files to process")

        for jsonl_path in jsonl_files:
            print(f"  Processing {jsonl_path.name}...")

            # Use the existing function to load NT types
            nt_types = load_nt_types_from_jsonl(str(jsonl_path))

            # Also need to get offsets from the JSONL for matching
            # We'll build: doc_name -> {(start_offset, end_offset): (eid, nt_type)}
            with open(jsonl_path, 'r') as f:
                for line in f:
                    doc = json.loads(line)
                    doc_name = doc['id']
                    doc_text = doc['text']

                    # Get NT types for this document
                    if doc_name not in nt_types:
                        continue

                    doc_nt_types = nt_types[doc_name]  # Maps eid -> nt_type

                    # Build offset mapping by finding each event in the text
                    doc_offset_mapping = {}

                    # Get events dict which has offsets (but they're token positions, not char positions)
                    # We need to use the actual character offsets from the Document parsing
                    # For now, we'll try to extract offsets from event_refs if available
                    event_refs = doc.get('event_refs', {})

                    if event_refs:
                        # Some docs have event_refs with proper metadata
                        for event_num, event_data in event_refs.items():
                            eid = event_data.get('eid')
                            start = event_data.get('start')

                            if eid and start is not None and eid in doc_nt_types:
                                # Find the event text to get end offset
                                # event_data might have 'text' or we extract from doc_text
                                event_text = event_data.get('text')
                                if event_text:
                                    end = start + len(event_text)
                                    offset_tuple = (start, end)
                                    doc_offset_mapping[offset_tuple] = (eid, doc_nt_types[eid])

                    nt_types_by_doc[doc_name] = doc_offset_mapping

        print(f"[OK] Loaded NT types for {len(nt_types_by_doc)} documents")

    except Exception as e:
        print(f"[WARNING] Failed to load NT types: {e}")
        print("Isolation experiments will be processed without NT type updates.")
        import traceback
        traceback.print_exc()

    total_processed = 0
    total_success = 0

    for results_dir, json_mode in RESULT_SOURCES:
        print(f"\n{'='*60}")
        print(f"Checking: {results_dir}")
        print(f"Mode: {json_mode}")
        print("=" * 60)

        if not results_dir.exists():
            print(f"[SKIP] Directory not found: {results_dir}")
            continue

        # rglob so we descend into per-run subdirectories (e.g. exp4_baseline_pairs/gpt_oss_120b_matres/).
        # Skip per-document caches — those contain DocumentResult pickles, not ExperimentResults.
        DOC_CACHE_DIR_PREFIXES = ("doc_cache",)
        pkl_files = [
            p for p in results_dir.rglob("*.pkl")
            if not any(
                part.startswith(DOC_CACHE_DIR_PREFIXES)
                for part in p.relative_to(results_dir).parts[:-1]
            )
        ]

        if not pkl_files:
            print(f"[SKIP] No pickle files found in {results_dir}")
            continue

        print(f"Found {len(pkl_files)} pickle file(s)")

        # Pass nt_types only for isolation experiments
        if json_mode == "isolated":
            nt_types_arg = nt_types_by_doc
        else:
            nt_types_arg = None

        for pkl_path in pkl_files:
            total_processed += 1
            if process_pickle(pkl_path, json_mode, nt_types_by_doc=nt_types_arg):
                total_success += 1

    print(f"\n{'='*60}")
    print(f"SUMMARY: {total_success}/{total_processed} files processed successfully")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run the sync script to update dashboard data:")
    print("   .venv/Scripts/python dashboard_new/sync_dashboard.py")
    print("2. Restart the dashboard dev server if running")

if __name__ == "__main__":
    main()







