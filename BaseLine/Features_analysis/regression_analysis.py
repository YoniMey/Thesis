import os
import json
import statsmodels.api as sm
import pandas as pd
from pathlib import Path

# Configuration
FEATURES_DIR = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/Features_analysis/Document_features")
OUTPUT_JS_FILE = Path("C:/Studies/MS/research/NEED_TO_FIND_A_NAME/Experiments/BaseLine/Features_analysis/regression_results.js")

def load_data(features_dir: Path):
    """Load feature data from JSON files."""
    data = []
    if not features_dir.exists():
        print(f"Error: Directory {features_dir} does not exist.")
        return None

    print(f"Loading features from {features_dir}...")
    for json_file in features_dir.glob("*.json"):
        try:
            with open(json_file, 'r') as f:
                doc_data = json.load(f)
                
                # Extract required fields
                # Y: difficulty_score
                # X: unknown_ratio, linearity_score, timex_count
                
                features = doc_data.get('features', {})
                difficulty = doc_data.get('difficulty_score')
                
                if difficulty is None:
                    continue
                    
                row = {
                    'difficulty_Z': difficulty,
                    'unknown_ratio': features.get('unknown_ratio', 0),
                    'linearity_score': features.get('linearity_score', 0),
                    'timex_count': features.get('timex_count', 0),
                    'doc_name': doc_data.get('doc_name')
                }
                data.append(row)
        except Exception as e:
            print(f"Error reading {json_file.name}: {e}")
            
    return pd.DataFrame(data)

def run_regression():
    print("Starting Regression Analysis...")
    
    df = load_data(FEATURES_DIR)
    if df is None or df.empty:
        print("No data found.")
        return

    print(f"Loaded {len(df)} records.")
    
    # Define Target (Y) and Features (X)
    Y = df['difficulty_Z']
    X = df[['unknown_ratio', 'linearity_score', 'timex_count']]
    
    # Crucial Step: Add constant
    X = sm.add_constant(X)
    
    # Fit OLS model
    model = sm.OLS(Y, X).fit()
    
    # Output Requirements
    print("\n" + "="*40)
    print("MODEL SUMMARY")
    print("="*40)
    print(model.summary())
    
    # Extract coefficients
    params = model.params
    const = params['const']
    w_unknown = params['unknown_ratio']
    w_linear = params['linearity_score']
    w_timex = params['timex_count']
    
    # Format Equation
    equation = f"Difficulty = ({w_unknown:.4f} * Unknown_Ratio) + ({w_linear:.4f} * Linearity_Score) + ({w_timex:.4f} * Timex_Count) + {const:.4f}"
    
    print("\n" + "="*40)
    print("FINAL EQUATION")
    print("="*40)
    print(equation)
    print("="*40 + "\n")
    
    # Calculate Predictions
    df['Predicted_Difficulty'] = model.predict(X)
    
    # Prepare Scatter Data
    scatter_data = []
    for idx, row in df.iterrows():
        scatter_data.append({
            "x": row['difficulty_Z'],
            "y": row['Predicted_Difficulty'],
            "doc": row['doc_name']
        })
    
    # Save results to JS for dashboard
    results_data = {
        "equation": equation,
        "r_squared": model.rsquared,
        "adj_r_squared": model.rsquared_adj,
        "f_pvalue": model.f_pvalue,
        "coefficients": {
            "const": {"value": const, "p_value": model.pvalues['const']},
            "unknown_ratio": {"value": w_unknown, "p_value": model.pvalues['unknown_ratio']},
            "linearity_score": {"value": w_linear, "p_value": model.pvalues['linearity_score']},
            "timex_count": {"value": w_timex, "p_value": model.pvalues['timex_count']}
        },
        "scatter_data": scatter_data,
        "summary_html": model.summary().as_html()
    }
    
    try:
        with open(OUTPUT_JS_FILE, 'w') as f:
            f.write("window.regressionData = ")
            json.dump(results_data, f, indent=2)
            f.write(";")
        print(f"Regression results saved to {OUTPUT_JS_FILE}")
    except Exception as e:
        print(f"Error saving JS file: {e}")

if __name__ == "__main__":
    run_regression()
