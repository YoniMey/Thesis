import sys
import os
import pickle
from pathlib import Path
import json

# Add current directory to path to allow imports
# current_dir = Path(__file__).parent.absolute()
# sys.path.append(str(current_dir))

try:
    from Results import ExperimentResults, DocumentResult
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
        
        # Enforce sklearn metrics mode for recomputation
        res.metrics_mode = "sklearn"
        if not hasattr(res, 'metrics_variants'):
            res.metrics_variants = {}
        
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

        if not hasattr(res, 'start_point'):
            res.start_point = start_point
        print(f"  Computing per-document metrics...")
        for doc_name, doc_res in res.doc_results.items():
            if not hasattr(doc_res, 'start_point'):
                doc_res.start_point = start_point
            if not hasattr(doc_res, 'y_gold'):
                doc_res.y_gold = []
            if not hasattr(doc_res, 'y_pred'):
                doc_res.y_pred = []
            if not hasattr(doc_res, 'metrics_variants'):
                doc_res.metrics_variants = {}
            # Force sklearn metrics mode for recomputation
            doc_res.metrics_mode = "sklearn"
            if not hasattr(doc_res, 'precision_micro'):
                doc_res.precision_micro = 0.0
            if not hasattr(doc_res, 'recall_micro'):
                doc_res.recall_micro = 0.0

            
            if not hasattr(doc_res, 'top_k_confusion_matrix'):
                doc_res.top_k_confusion_matrix = {}
            
            # Ensure unique_responses exists (initialize if missing)
            if not hasattr(doc_res, 'unique_responses'):
                doc_res.unique_responses = []
                doc_res.pair_response_map = {}

            doc_res.compute_all()
            
            
            # Migrate responses if we have predictions_responses but unique_responses is empty
            if not doc_res.unique_responses:
                predictions_responses = getattr(doc_res, 'predictions_responses', None)
                if predictions_responses:
                    print(f"  Migrating responses for {doc_name}...")
                    doc_res.set_predictions_responses(predictions_responses)
            
        # 3. Recompute GLOBAL metrics 
        print(f"  Computing global metrics...")
        if not hasattr(res, 'top_k_confusion_matrix'):
            res.top_k_confusion_matrix = {}
        if not hasattr(res, 'top_k_metrics'):
            res.top_k_metrics = {}
        if not hasattr(res, 'precision_micro'):
            res.precision_micro = 0.0
        if not hasattr(res, 'recall_micro'):
            res.recall_micro = 0.0
        

        # Initialize new correlation and distance metrics
        if not hasattr(res, 'point_biserial'):
            res.point_biserial = 0.0
            res.avg_dist_correct = 0.0
            res.avg_dist_incorrect = 0.0
        
        if not hasattr(res, 'tlink_count_correlation'):
            res.tlink_count_correlation = []
        
        if not hasattr(res, 'word_count_correlation'):
            res.word_count_correlation = []

        res.compute_all()
        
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







