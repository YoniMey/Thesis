"""
Sync Script for TRE Dashboard

This script syncs experiment results and dataset files to the dashboard data folder.
It supports multiple experiment modes (closure, pairs, isolated) and datasets.

Usage:
    python sync_dashboard.py

The script will:
1. Find all JSON result files in the configured results directories
2. Copy them to the dashboard src/data folder with prefixed filenames
3. Load dataset pickle files and convert them to JSON format
4. Generate an index.js file that exports all experiments and datasets
"""

import os
import sys
import json
import pickle
import shutil
from pathlib import Path
from datetime import datetime

# Add parent directory and src to path so we can import Document module
SCRIPT_DIR = Path(__file__).parent
PARENT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PARENT_DIR))
sys.path.insert(0, str(PARENT_DIR / "src"))

# Configuration
BASE_DIR = Path(__file__).parent.parent  # Final/ directory

# Results directories
RESULTS_DIRS = {
    "closure": BASE_DIR / "results" / "tlinks_closure_experiments",
    "pairs": BASE_DIR / "results" / "pairs_batch_experiments",
    "isolated": BASE_DIR / "results" / "isolation_experiments",
}

# Dataset directories
DATASET_DIRS = {
    "timebankNT": BASE_DIR / "data" / "TimebankNT",
    "withNT": BASE_DIR / "data",  # Contains a1_documents_with_nt.pkl
}

# Output directory
DASHBOARD_DATA_DIR = Path(__file__).parent / "src" / "data"
INDEX_FILE = DASHBOARD_DATA_DIR / "index.js"


def load_pickle_dataset(pkl_path: Path) -> dict:
    """Load a pickled dataset and convert to JSON-serializable format."""
    try:
        # Try to import Document module for unpickling
        try:
            from tre.domain import document
            from tre.domain import entities
        except ImportError as ie:
            print(f"  Warning: Could not import Document module: {ie}")

        with open(pkl_path, 'rb') as f:
            docs = pickle.load(f)

        # Convert Document objects to dictionaries
        dataset = {
            "id": pkl_path.stem,
            "name": pkl_path.stem.replace("_", " ").title(),
            "documents": []
        }

        for doc in docs:
            # Handle both Document objects and dict-like objects
            doc_dict = {
                "id": getattr(doc, 'doc_id', None) or getattr(doc, 'name', str(len(dataset["documents"]))),
                "name": getattr(doc, 'name', f"doc_{len(dataset['documents'])}"),
                "text": getattr(doc, 'text', "") or getattr(doc, 'marked_text', ""),
                "metadata": {
                    "numEvents": len(getattr(doc, 'events', []) or []),
                    "numTimexes": len(getattr(doc, 'timexs', []) or getattr(doc, 'timexes', []) or []),
                    "numTlinks": len(getattr(doc, 'tlinks', []) or []),
                }
            }

            # Extract entities
            events = getattr(doc, 'events', []) or []
            timexes = getattr(doc, 'timexs', []) or getattr(doc, 'timexes', []) or []

            # Get NT annotations dict if available
            nt_annotations = getattr(doc, 'nt_annotations', {}) or {}

            doc_dict["events"] = []
            for i, e in enumerate(events):
                entity_id = str(getattr(e, 'id', None) or getattr(e, 'eid', f"e{i}"))
                event_data = {
                    "id": entity_id,
                    "text": str(getattr(e, 'text', "")),
                    "start": int(getattr(e, 'start', -1) or -1),
                    "end": int(getattr(e, 'end', -1) or -1),
                    "tense": getattr(e, 'tense', None),
                    "aspect": getattr(e, 'aspect', None),
                    "polarity": getattr(e, 'polarity', None),
                }
                # Try to get NT annotations using event instance ID (eiid)
                # NT annotations use eiid format (e.g., 'ei392') not eid format (e.g., 'e32')
                instances = getattr(e, 'instances', []) or []
                nt_found = False
                for inst in instances:
                    eiid = getattr(inst, 'eiid', None)
                    if eiid and eiid in nt_annotations:
                        nt = nt_annotations[eiid]
                        event_data["ntType"] = nt.get("nt_type", None)
                        event_data["ntBranch"] = nt.get("branch", None)
                        event_data["ntTime"] = nt.get("time", None)
                        event_data["ntFactuality"] = nt.get("factuality", None)
                        event_data["eiid"] = eiid  # Include the instance ID for reference
                        nt_found = True
                        break
                # Fallback: try entity_id directly (in case some datasets use eid)
                if not nt_found and entity_id in nt_annotations:
                    nt = nt_annotations[entity_id]
                    event_data["ntType"] = nt.get("nt_type", None)
                    event_data["ntBranch"] = nt.get("branch", None)
                    event_data["ntTime"] = nt.get("time", None)
                    event_data["ntFactuality"] = nt.get("factuality", None)
                doc_dict["events"].append(event_data)

            doc_dict["timexes"] = []
            for i, t in enumerate(timexes):
                entity_id = str(getattr(t, 'id', None) or getattr(t, 'tid', f"t{i}"))
                timex_data = {
                    "id": entity_id,
                    "text": str(getattr(t, 'text', "")),
                    "start": int(getattr(t, 'start', -1) or -1),
                    "end": int(getattr(t, 'end', -1) or -1),
                    "type": getattr(t, 'type', None),
                    "value": getattr(t, 'value', None),
                }
                # Add NT annotations if available for this entity
                if entity_id in nt_annotations:
                    nt = nt_annotations[entity_id]
                    timex_data["ntType"] = nt.get("nt_type", None)
                    timex_data["ntBranch"] = nt.get("branch", None)
                    timex_data["ntTime"] = nt.get("time", None)
                    timex_data["ntFactuality"] = nt.get("factuality", None)
                doc_dict["timexes"].append(timex_data)

            # Extract tlinks
            tlinks = getattr(doc, 'tlinks', []) or []
            doc_dict["tlinks"] = [
                {
                    "id": str(getattr(tl, 'id', None) or f"tl{i}"),
                    "entity1Id": str(getattr(tl, 'entity1_id', None) or getattr(tl, 'source_id', None) or getattr(tl, 'entity1', {}).get('id', '') if hasattr(getattr(tl, 'entity1', None), 'get') else getattr(getattr(tl, 'entity1', None), 'id', '') if getattr(tl, 'entity1', None) else ''),
                    "entity2Id": str(getattr(tl, 'entity2_id', None) or getattr(tl, 'target_id', None) or getattr(tl, 'entity2', {}).get('id', '') if hasattr(getattr(tl, 'entity2', None), 'get') else getattr(getattr(tl, 'entity2', None), 'id', '') if getattr(tl, 'entity2', None) else ''),
                    "relationType": str(getattr(tl, 'relation', "UNKNOWN")),
                }
                for i, tl in enumerate(tlinks)
            ]

            dataset["documents"].append(doc_dict)

        return dataset

    except Exception as e:
        import traceback
        print(f"Error loading pickle {pkl_path}: {e}")
        traceback.print_exc()
        return None


def sync_experiments():
    """Sync experiment result JSON files to the dashboard."""
    experiments = []
    imports = []

    for mode_key, results_dir in RESULTS_DIRS.items():
        if not results_dir.exists():
            print(f"[SKIP] Results directory not found: {results_dir}")
            continue

        json_files = list(results_dir.glob("*.json"))
        if not json_files:
            print(f"[SKIP] No JSON files in {results_dir}")
            continue

        print(f"[OK] Found {len(json_files)} experiments in {mode_key}")

        for i, file_path in enumerate(json_files):
            try:
                # Read and modify experiment data
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                # Update ID to be unique
                original_id = data.get('id', file_path.stem)
                data['id'] = f"{mode_key}_{original_id}"

                # Set mode if not present
                if 'mode' not in data:
                    if 'start_point' in mode_key or 'sp' in mode_key:
                        data['mode'] = f"{mode_key.replace('_sp', '')}_start_point"
                    else:
                        data['mode'] = mode_key

                # Copy to dashboard data dir
                new_filename = f"{mode_key}_{file_path.name}"
                dest_path = DASHBOARD_DATA_DIR / new_filename

                with open(dest_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2)

                # Track for index.js
                var_name = f"exp_{mode_key}_{i}"
                imports.append(f"import {var_name} from './{new_filename}';")
                experiments.append(var_name)

                print(f"  - Synced: {file_path.name}")

            except Exception as e:
                print(f"  - Error with {file_path.name}: {e}")

    return imports, experiments


def sync_datasets():
    """Sync dataset pickle files to the dashboard as JSON."""
    datasets = []
    imports = []

    for ds_key, ds_dir in DATASET_DIRS.items():
        if not ds_dir.exists():
            print(f"[SKIP] Dataset directory not found: {ds_dir}")
            continue

        # Look for pickle files
        pkl_files = list(ds_dir.glob("*.pkl"))
        if not pkl_files:
            print(f"[SKIP] No pickle files in {ds_dir}")
            continue

        print(f"[OK] Found {len(pkl_files)} dataset files in {ds_key}")

        for i, pkl_path in enumerate(pkl_files):
            dataset = load_pickle_dataset(pkl_path)
            if not dataset:
                continue

            # Save as JSON
            json_filename = f"dataset_{ds_key}_{pkl_path.stem}.json"
            dest_path = DASHBOARD_DATA_DIR / json_filename

            try:
                with open(dest_path, 'w', encoding='utf-8') as f:
                    json.dump(dataset, f, indent=2)

                var_name = f"dataset_{ds_key}_{i}"
                imports.append(f"import {var_name} from './{json_filename}';")
                datasets.append(var_name)

                print(f"  - Synced dataset: {pkl_path.name} ({len(dataset['documents'])} docs)")

            except Exception as e:
                print(f"  - Error saving {pkl_path.name}: {e}")

    return imports, datasets


def generate_index_file(exp_imports, exp_vars, ds_imports, ds_vars):
    """Generate the index.js file for the dashboard."""
    content = f"""// Auto-generated by sync_dashboard.py
// Last updated: {datetime.now().isoformat()}

// Experiment imports
{chr(10).join(exp_imports) if exp_imports else '// No experiments found'}

// Dataset imports
{chr(10).join(ds_imports) if ds_imports else '// No datasets found'}

// Exports
export const experiments = [{', '.join(exp_vars) if exp_vars else ''}];
export const datasets = [{', '.join(ds_vars) if ds_vars else ''}];
"""

    with open(INDEX_FILE, 'w', encoding='utf-8') as f:
        f.write(content)

    print(f"\n[OK] Generated {INDEX_FILE}")
    print(f"     - {len(exp_vars)} experiments")
    print(f"     - {len(ds_vars)} datasets")


def main():
    print("=" * 60)
    print("TRE Dashboard Sync Script")
    print("=" * 60)
    print()

    # Ensure data directory exists
    DASHBOARD_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Sync experiments
    print("Syncing experiments...")
    exp_imports, exp_vars = sync_experiments()
    print()

    # Sync datasets
    print("Syncing datasets...")
    ds_imports, ds_vars = sync_datasets()
    print()

    # Generate index file
    generate_index_file(exp_imports, exp_vars, ds_imports, ds_vars)

    print()
    print("=" * 60)
    print("Sync complete! Run 'npm run dev' to start the dashboard.")
    print("=" * 60)


if __name__ == "__main__":
    main()
