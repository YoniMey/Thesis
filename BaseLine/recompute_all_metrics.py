import sys
import os
import pickle
from pathlib import Path
import json

# Add current directory to path to allow imports
# current_dir = Path(__file__).parent.absolute()
# sys.path.append(str(current_dir))

try:
    from Results import ExperimentResults, DocumentResult, calculate_documents_difficulty
    from Document import Document, Entity, TLink
    from entities import EventInstance
    from temporal_relations import Relations
except ImportError as e:
    print(f"Import Error: {e}")
    print("Ensure you are running this script from the correct environment.")
    sys.exit(1)

# Configuration
TLINKS_RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/tlinks_extraction_results")
PAIRS_RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/pairs_classification_results")
START_POINTS_TLINKS_RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/tlinks_extraction_results_start_points")
# START_POINTS_PAIRS_RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/pairs_classification_results_start_points")
START_POINTS_CALIBRATED_RESULTS_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/tlinks_extraction_confidence_results_start_points")

# List of documents to exclude from metrics recomputation
DOCS_TO_EXCLUDE = [
    "ed980111.1130.0089", 
]

def process_pickle(pkl_path, mode):
    mod_dir = "tlinks_extraction_results" if mode == "closure" or mode == "start_point_closure" else "pairs_classification_results" if mode == "pairs" or mode == "start_point_pairs" else None
    start_point = True if mode == "start_point_closure" or mode == "start_point_pairs" else False
    # save_dir_path = fr"C:\Studies\MS\research\NEED_TO_FIND_A_NAME\Experiments\BaseLine\results\{mod_dir}"
    
    # # Ensure output dir exists
    # os.makedirs(save_dir_path, exist_ok=True)

    try:
        print(f"Processing {pkl_path.name}...")
        
        with open(pkl_path, 'rb') as f:
            res = pickle.load(f)
            
        if not hasattr(res, 'mean_score'):
            res.mean_score = 0.0
        if not hasattr(res, 'std_score'):
            res.std_score = 0.0

        
        # Remove excluded documents
        if DOCS_TO_EXCLUDE:
            original_count = len(res.doc_results)
            res.doc_results = {
                name: doc_res 
                for name, doc_res in res.doc_results.items() 
                if name not in DOCS_TO_EXCLUDE
            }
            removed_count = original_count - len(res.doc_results)
            if removed_count > 0:
                print(f"  Excluded {removed_count} documents defined in DOCS_TO_EXCLUDE.")

        for doc_name, doc_res in res.doc_results.items():
            if not hasattr(doc_res, 'z_score'):
                doc_res.z_score = 0.0
            doc_res.compute_all()
            
        res.compute_all()

        print(f"  Calculating Document Difficulty...")
        calculate_documents_difficulty(res)
        
        # 4. Save Pickle
        print(f"  Saving pickle...")
        res.save_result_object()
        
        # 5. Save JSON 
        print(f"  Saving JSON...")
        res.to_json(save=True, mode=mode)
        
        print(f"  [OK] Updated {pkl_path.name}")
        
    except Exception as e:
        print(f"  [ERROR] Failed {pkl_path.name}: {e}")
        import traceback
        traceback.print_exc()

def main():
    sources = [
        (TLINKS_RESULTS_DIR, "closure"),
        (PAIRS_RESULTS_DIR, "pairs"),
        (START_POINTS_TLINKS_RESULTS_DIR, "start_point_closure"),
        (START_POINTS_CALIBRATED_RESULTS_DIR, "start_point_closure_calibrated"),
        # (START_POINTS_PAIRS_RESULTS_DIR, "start_point_pairs")
    ]
    
    for d, mode in sources:
        if d.exists():
            files = list(d.glob("*.pkl"))
            print(f"Found {len(files)} pickles in {d} (mode={mode})")
            for f in files:
                process_pickle(f, mode)
        else:
            print(f"Directory not found: {d}")

if __name__ == "__main__":
    main()







