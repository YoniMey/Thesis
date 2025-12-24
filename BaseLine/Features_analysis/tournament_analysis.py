import os
import pickle
import json
import numpy as np
from pathlib import Path
from scipy.stats import kendalltau
from typing import List, Dict, Tuple
import sys
# Add parent directory to path to allow importing from BaseLine
current_dir = Path(__file__).parent.resolve()
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.append(str(parent_dir))

try:
    from DocumentFeatures import DocumentFeatures
except ImportError:
    from Features_analysis.DocumentFeatures import DocumentFeatures

from Results import ExperimentResults, DocumentResult


# Configuration: Directories to load results from
RESULTS_DIRS = [
    Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/tlinks_extraction_results_start_points"),
    Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/results/tlinks_extraction_confidence_results_start_points"),
]

OUTPUT_FILE = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/Features_analysis/tournament_results.json")
FEATURES_OUTPUT_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/Features_analysis/Document_features")
DOCS_PATH = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/data/TimebankNT/timebankNT_start_point_docs_clean_timex_filled.pkl")

def load_results(directories: List[Path]) -> List[ExperimentResults]:
    """Load all pickle files from specified directories."""
    all_results = []
    for d in directories:
        if not d.exists():
            print(f"Warning: Directory not found: {d}")
            continue
            
        print(f"Loading results from {d}...")
        for pkl_file in d.glob("*.pkl"):
            try:
                with open(pkl_file, 'rb') as f:
                    res = pickle.load(f)
                    if isinstance(res, ExperimentResults):
                        all_results.append(res)
                        print(f"  Loaded {pkl_file.name}")
            except Exception as e:
                print(f"  Error loading {pkl_file.name}: {e}")
    return all_results

def load_documents(path: Path) -> Dict[str, any]:
    """Load documents from pickle file."""
    if not path.exists():
        print(f"Warning: Documents file not found: {path}")
        return {}
        
    print(f"Loading documents from {path}...")
    try:
        with open(path, 'rb') as f:
            docs = pickle.load(f)
            # Assuming docs is a list of Document objects
            if isinstance(docs, list):
                return {doc.name: doc for doc in docs}
            else:
                return docs
    except Exception as e:
        print(f"Error loading documents: {e}")
        return {}

def run_tournament():
    print("Starting Document Difficulty Tournament...")
    
    # 1. Load Results
    results_list = load_results(RESULTS_DIRS)
    if not results_list:
        print("No results loaded. Exiting.")
        return

    # 2. Aggregate Z-Scores (Y) and collect Documents
    # Map doc_name -> list of z_scores
    doc_z_scores: Dict[str, List[float]] = {}
    
    print("Aggregating Z-scores...")
    for exp_res in results_list:
        for doc_name, doc_res in exp_res.doc_results.items():
            if doc_name not in doc_z_scores:
                doc_z_scores[doc_name] = []
            
            # doc_res.z_score should populate if calculate_documents_difficulty was run. 
            if hasattr(doc_res, 'z_score'):
                doc_z_scores[doc_name].append(doc_res.z_score)
            else:
                print(f"Warning: No z_score for {doc_name} in {exp_res.id}")

    # Build a map of actual Document objects
    # Prioritize loading from the specified pickle file
    print("Collecting Document objects...")
    doc_objects = load_documents(DOCS_PATH)
    
    # Fallback to collecting from results if doc not found (or if DOCS_PATH failed)


    # 3. Calculate Difficulty Y and Extract Features X
    print("Calculating Document Difficulty and Extracting Features...")
    
    tournament_data = [] # List of dicts with 'difficulty' and 'features'
    
    for doc_name, z_scores in doc_z_scores.items():
        if not z_scores:
            continue
        if doc_name not in doc_objects:
            print(f"Warning: Document object not found for {doc_name}")
            continue
            
        # Calculate Y: Average Z-score with negative sign
        # Higher Y = Harder (Low performance)
        avg_z = np.mean(z_scores)
        difficulty_y = float(-1.0 * avg_z)
        
        doc = doc_objects[doc_name]
        
        # Extract X
        features_extractor = DocumentFeatures(doc, difficulty_score=difficulty_y)
        features_dict = features_extractor.calculate_all()
        
        # Save individual feature files
        features_extractor.save(str(FEATURES_OUTPUT_DIR))
        
        tournament_data.append({
            "doc_name": doc_name,
            "y": difficulty_y,
            "x": features_dict
        })

    if not tournament_data:
        print("No valid tournament data valid. Exiting.")
        return

    print(f"Processed {len(tournament_data)} documents.")

    # 4. Statistical Analysis (The Tournament)
    print("Running Correlation Tests...")
    
    # Get all feature keys
    feature_keys = list(tournament_data[0]["x"].keys())
    
    results = []
    
    Y = [d["y"] for d in tournament_data]
    
    for feature_name in feature_keys:
        X = [d["x"].get(feature_name, 0) for d in tournament_data]
        
        # Kendall's Tau
        # Handle NaN or Inf?
        # Assuming clean data from DocumentFeatures safe_div
        
        tau, p_value = kendalltau(X, Y)
        
        # Handle NaN result from scipy (e.g. constant input)
        if np.isnan(tau):
            tau = 0.0
        if np.isnan(p_value):
            p_value = 1.0
            
        results.append({
            "feature": feature_name,
            "tau": float(tau),
            "p_value": float(p_value),
            "significant": bool(p_value < 0.05)
        })
        
    # Sort by absolute Tau descending
    results.sort(key=lambda item: abs(item["tau"]), reverse=True)
    
    # Add Rank
    for i, res in enumerate(results):
        res["rank"] = i + 1

    # 5. Output Generation
    print("Generating Output...")
    
    # Helper to serialize for JSON
    output_data = {
        "standings": results,
        "raw_data": tournament_data  # For scatter plots: list of {doc_name, y, x: {feat: val, ...}}
    }
    
    # Ensure directory exists
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    # Save as JSON (keep for reference)
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(output_data, f, indent=2)
        
    # Save as JS for local dashboard (bypasses CORS)
    js_output_file = OUTPUT_FILE.with_suffix('.js') # tournament_results.js
    with open(js_output_file, 'w') as f:
        f.write("window.tournamentData = ")
        json.dump(output_data, f, indent=2)
        f.write(";")
        
    print(f"Tournament Results saved to {OUTPUT_FILE} and {js_output_file}")
    print("Top 5 Features:")
    for res in results[:5]:
        print(f"  {res['rank']}. {res['feature']}: Tau={res['tau']:.4f}, P={res['p_value']:.4e} {'(Sig)' if res['significant'] else ''}")

if __name__ == "__main__":
    run_tournament()
