import os
import shutil
import json
import glob
from pathlib import Path

# Configuration
RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/tlinks_extraction_results")  # Where Python saves results
DASHBOARD_DATA_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/dashboard/src/data") # Where React needs them
INDEX_FILE = DASHBOARD_DATA_DIR / "index.js"

def sync_results_to_dashboard():
    """
    1. Finds all JSON result files in RESULTS_DIR.
    2. Copies them to DASHBOARD_DATA_DIR.
    3. Generates an index.js file that exports all of them as a list.
    """
    
    if not RESULTS_DIR.exists():
        print(f"❌ Results directory not found: {RESULTS_DIR}")
        return

    if not DASHBOARD_DATA_DIR.exists():
        print(f"❌ Dashboard data directory not found: {DASHBOARD_DATA_DIR}")
        return

    # Find all JSON files
    json_files = list(RESULTS_DIR.glob("*.json"))
    
    if not json_files:
        print("⚠️ No result JSON files found.")
        return

    exported_vars = []
    imports = []
    
    print(f"Found {len(json_files)} experiments. Syncing...")

    # Copy files and build import statements
    for i, file_path in enumerate(json_files):
        filename = file_path.name
        dest_path = DASHBOARD_DATA_DIR / filename
        
        # Copy the file
        shutil.copy2(file_path, dest_path)
        
        # Prepare JS import
        var_name = f"exp_{i}"
        imports.append(f"import {var_name} from './{filename}';")
        exported_vars.append(var_name)
        print(f"  - Copied {filename}")

    # Generate index.js
    js_content = "\n".join(imports) + "\n\n"
    js_content += f"export const experiments = [{', '.join(exported_vars)}];\n"
    
    with open(INDEX_FILE, "w") as f:
        f.write(js_content)
    
    print(f"\n✅ Successfully generated {INDEX_FILE}")
    print("Now you can use 'import { experiments } from \"./data\"' in your React App.")

if __name__ == "__main__":
    sync_results_to_dashboard()

