from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from src.data_generation import generate_student_data
from src.analysis import summarize_data
from src.visualization import create_visualizations
from src.modeling import train_and_evaluate

ROOT = Path(__file__).resolve().parent

def main():
    raw_path = ROOT / "data" / "raw" / "student_performance.csv"
    df = generate_student_data(n=5000, random_state=42)
    df.to_csv(raw_path, index=False)

    summarize_data(df, ROOT / "reports" / "tables")
    create_visualizations(df, ROOT / "reports" / "figures")
    results, best_name, predictions = train_and_evaluate(
        df, ROOT / "models", ROOT / "reports" / "tables"
    )

    print("\\nDATASET CREATED")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    print("\\nMODEL EVALUATION")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\\nBest model by RMSE: {best_name}")
    print("\\nAll outputs saved inside the project folders.")

if __name__ == "__main__":
    main()
