from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

def create_visualizations(df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Matplotlib histogram is used for broad compatibility across environments.
    plt.figure(figsize=(8, 5))
    plt.hist(df["Final_Marks"], bins=30, edgecolor="black")
    plt.title("Distribution of Final Student Marks")
    plt.xlabel("Final Marks")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(output_dir / "final_marks_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 6))
    corr = df.select_dtypes(include="number").corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Between Numerical Features")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_correlation.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(df["Study_Hours_Per_Day"], df["Final_Marks"], alpha=0.35)
    plt.title("Study Hours and Final Marks")
    plt.xlabel("Study Hours Per Day")
    plt.ylabel("Final Marks")
    plt.tight_layout()
    plt.savefig(output_dir / "study_hours_vs_marks.png", dpi=150)
    plt.close()
