"""Exploratory data analysis for the salary dataset. Saves plots to reports/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from data_prep import load_data

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def _save(fig, name: str) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / name, dpi=150)
    plt.close(fig)


def run_eda() -> None:
    df = load_data()

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["MonthlyIncome"], bins=40, kde=True, ax=ax)
    ax.set_title("Monthly Income Distribution")
    _save(fig, "income_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="JobLevel", y="MonthlyIncome", hue="JobLevel",
                palette="viridis", legend=False, ax=ax)
    ax.set_title("Income by Job Level")
    _save(fig, "income_by_job_level.png")

    print(f"EDA plots saved to {REPORTS_DIR}")


if __name__ == "__main__":
    run_eda()
