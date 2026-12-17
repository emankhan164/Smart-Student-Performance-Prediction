from pathlib import Path
import pandas as pd

def summarize_data(df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = df.describe(include="all").transpose()
    summary.to_csv(output_dir / "dataset_summary.csv")
    missing = df.isna().sum().rename("Missing_Values").to_frame()
    missing.to_csv(output_dir / "missing_values.csv")
    return summary
