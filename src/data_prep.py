"""Data preparation for the salary prediction model.

Dataset: IBM HR Analytics Employee dataset (public, 1,470 employees).
Target: MonthlyIncome (USD/month).
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "hr_employee_data.csv"
TARGET = "MonthlyIncome"

NUMERIC_FEATURES = ["Age", "TotalWorkingYears", "YearsAtCompany", "JobLevel", "Education"]
CATEGORICAL_FEATURES = ["Department", "JobRole", "Gender", "OverTime", "BusinessTravel"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and clean the raw HR data (utf-8-sig strips the BOM in the header)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.drop_duplicates()
    df = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]].dropna()
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that capture career progression."""
    df = df.copy()
    # Share of a person's career spent at this company (loyalty signal).
    df["CompanyTenureRatio"] = df["YearsAtCompany"] / df["TotalWorkingYears"].clip(lower=1)
    # Years of experience before joining.
    df["PriorExperience"] = (df["TotalWorkingYears"] - df["YearsAtCompany"]).clip(lower=0)
    return df
