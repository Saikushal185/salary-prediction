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

    fig, ax = plt.subplots(figsize=(10, 5))
    order = df.groupby("JobRole")["MonthlyIncome"].median().sort_values().index
    sns.boxplot(data=df, x="MonthlyIncome", y="JobRole", order=order, ax=ax)
    ax.set_title("Income by Job Role")
    _save(fig, "income_by_job_role.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x="TotalWorkingYears", y="MonthlyIncome",
                    hue="JobLevel", palette="viridis", alpha=0.6, ax=ax)
    ax.set_title("Income vs Total Working Years")
    _save(fig, "income_vs_experience.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Numeric Feature Correlations")
    _save(fig, "correlation_heatmap.png")

    print(f"EDA plots saved to {REPORTS_DIR}")


if __name__ == "__main__":
    run_eda()
