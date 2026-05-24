import sys
import os
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from decision_engine.recommender import recommend_berth

TERMINAL_TO_VESSEL_TYPE = {
    "Oil Terminal": "Oil",
    "Chennai Container (CCTL) Terminal": "Container",
    "Chennai International (CITPL) Terminal": "Container",
    "Jawahar Terminal": "General Cargo",
    "Ambedkar Terminal": "General Cargo",
}

def infer_vessel_type(row):
    """Infer vessel type from terminal when VesselType is missing."""
    vt = row.get("VesselType")
    if pd.notna(vt) and str(vt).strip().lower() not in ("", "nan", "none"):
        return str(vt).strip()
    terminal = str(row.get("terminal", ""))
    return TERMINAL_TO_VESSEL_TYPE.get(terminal, "General Cargo")

def load_data(filepath):
    df = pd.read_excel(filepath)
    # Filter rows with valid assigned berths
    df = df.dropna(subset=['berth'])
    return df

def evaluate():
    filepath = 'sample_data/PortCall_LogData-Chennai-2025June-Dec.xlsx'
    df = load_data(filepath)
    
    total = 0
    top1 = 0
    top3 = 0
    top5 = 0
    
    results = []
    # Process all 908 rows
    df_sample = df.copy()
    
    print(f"Starting evaluation on {len(df_sample)} rows...")
    for _, row in df_sample.iterrows():
        try:
            # Infer vessel type if missing
            vtype = infer_vessel_type(row)
            
            # create vessel dict
            vessel = {
                "name": str(row.get("Name", "Unknown")),
                "vessel_type": vtype,
                "cargo_type": vtype, 
                "loa": float(row.get("loa", 0)) if pd.notna(row.get("loa")) else 0.0,
                "draft": float(row.get("ADRAUGHT", row.get("draught", 0))) if pd.notna(row.get("ADRAUGHT", row.get("draught"))) else 0.0,
                "beam": float(row.get("breadthExtreme", 0)) if pd.notna(row.get("breadthExtreme")) else 0.0,
                "dwt": float(row.get("Dwt", 0)) if pd.notna(row.get("Dwt")) else 0.0,
            }
            
            # Use berth name for matching as codes differ
            assigned_name = str(row.get("berth", "")).strip().lower()
            
            options = recommend_berth(vessel, "chennai", top_k=5)
            
            rank = -1
            top_options = []
            for opt in options:
                opt_name = str(opt.berth_name).strip().lower()
                top_options.append(f"{opt.rank}:{opt.berth_name}(S:{opt.suitability_score:.1f}%)")
                if opt_name == assigned_name:
                    rank = opt.rank
            
            if rank != -1:
                if rank == 1: top1 += 1
                if rank <= 3: top3 += 1
                if rank <= 5: top5 += 1
            
            status = "PASS" if rank != -1 and rank <= 3 else "FAIL"
            
            results.append({
                "vessel_name": vessel["name"],
                "vessel_type": vessel["vessel_type"],
                "loa": vessel["loa"],
                "draft": vessel["draft"],
                "beam": vessel["beam"],
                "assigned_name": assigned_name,
                "rank": rank,
                "status": status,
                "top_5_recommended": " | ".join(top_options)
            })
            total += 1
            
            if total % 10 == 0:
                print(f"Processed {total} rows... Top3 Acc: {top3/total:.2%}")
                pd.DataFrame(results).to_csv('tests/evaluation_results.csv', index=False)
                
        except Exception as e:
            results.append({
                "vessel_name": str(row.get("Name", "Unknown")),
                "status": "ERROR",
                "rank": -1,
                "matched": str(e)
            })
            total += 1

    print(f"\nEvaluation Complete: {total} rows")
    if total > 0:
        print(f"Top 1 Accuracy: {top1/total:.2%}")
        print(f"Top 3 Accuracy: {top3/total:.2%}")
        print(f"Top 5 Accuracy: {top5/total:.2%}")
    
    results_df = pd.DataFrame(results)
    results_df.to_csv('tests/evaluation_results.csv', index=False)
    
    # Dump top failures
    failures = results_df[results_df['status'] == 'FAIL'].copy()
    failures.to_csv('tests/evaluation_failures.csv', index=False)
    print("Results saved to tests/evaluation_results.csv and tests/evaluation_failures.csv")

if __name__ == '__main__':
    evaluate()
