import os
import shutil
import json
import glob
from pathlib import Path

# Configuration
TLINKS_RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/tlinks_extraction_results")
PAIRS_RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/pairs_classification_results")
START_POINTS_TLINKS_RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/tlinks_extraction_results_start_points")
CONFIDENCE_TLINKS_RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/tlinks_extraction_confidence_results")
START_POINTS_CONFIDENCE_TLINKS_RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/tlinks_extraction_confidence_results_start_points")

DASHBOARD_DATA_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/dashboard/src/data") # Where React needs them
INDEX_FILE = DASHBOARD_DATA_DIR / "index.js"

def sync_results_to_dashboard():
    """
    1. Finds all JSON result files in TLINKS_RESULTS_DIR and PAIRS_RESULTS_DIR.
    2. Copies them to DASHBOARD_DATA_DIR with prefixes and UPDATED IDs to avoid collisions.
    3. Generates an index.js file that exports all of them as a list.
    """
    
    # Track files from each directory separately
    sources = [
        # ("tlinks", TLINKS_RESULTS_DIR),
        # ("pairs", PAIRS_RESULTS_DIR),
        # ("start_points_tlinks", START_POINTS_TLINKS_RESULTS_DIR),
        ("confidence_tlinks", CONFIDENCE_TLINKS_RESULTS_DIR),
        ("start_points_confidence_tlinks", START_POINTS_CONFIDENCE_TLINKS_RESULTS_DIR)
    ]
    
    if not DASHBOARD_DATA_DIR.exists():
        print(f"❌ Dashboard data directory not found: {DASHBOARD_DATA_DIR}")
        return

    exported_vars = []
    imports = []
    total_found = 0

    for prefix, source_dir in sources:
        if not source_dir.exists():
            print(f"⚠️ Results directory not found: {source_dir}")
            continue

        json_files = list(source_dir.glob("*.json"))
        if not json_files:
            continue

        print(f"Found {len(json_files)} experiments in {prefix}. Syncing...")
        total_found += len(json_files)

        for i, file_path in enumerate(json_files):
            filename = file_path.name
            new_filename = f"{prefix}_{filename}"
            dest_path = DASHBOARD_DATA_DIR / new_filename
            
            # Read, Modify ID, and Write
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Modify ID to ensure uniqueness in the dashboard
                original_id = data.get('id', 'unknown_id')
                data['id'] = f"{prefix}_{original_id}"
                
                with open(dest_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2)
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                # Fallback to copy if json edit fails, though id collision will persist
                shutil.copy2(file_path, dest_path)

            # Prepare JS import
            var_name = f"{prefix}_exp_{i}"
            imports.append(f"import {var_name} from './{new_filename}';")
            exported_vars.append(var_name)
            print(f"  - Copied {filename} -> {new_filename} (ID prefixed)")

    if total_found == 0:
        print("⚠️ No result JSON files found.")
        return

    # Generate index.js
    js_content = "\n".join(imports) + "\n\n"
    js_content += f"export const experiments = [{', '.join(exported_vars)}];\n"
    
    with open(INDEX_FILE, "w") as f:
        f.write(js_content)
    
    print(f"\n[OK] Successfully generated {INDEX_FILE}")
    print("Now you can use 'import { experiments } from \"./data\"' in your React App.")

if __name__ == "__main__":
    sync_results_to_dashboard()
