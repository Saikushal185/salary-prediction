"""Data preparation for the salary prediction model.

Dataset: IBM HR Analytics Employee dataset (public, 1,470 employees).
Target: MonthlyIncome (USD/month).
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "hr_employee_data.csv"
TARGET = "MonthlyIncome"

# Predictors an HR user can realistically supply in the app.
NUMERIC_FEATURES = ["Age", "TotalWorkingYears", "YearsAtCompany", "JobLevel", "Education"]
CATEGORICAL_FEATURES = ["Department", "JobRole", "Gender", "OverTime", "BusinessTravel"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and clean the raw HR data (utf-8-sig strips the BOM in the header)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.drop_duplicates()
    # Keep only modeling columns; dataset has no missing values, but guard anyway.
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


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categoricals; keeps numeric columns untouched."""
    return pd.get_dummies(df, columns=CATEGORICAL_FEATURES, drop_first=True)


def get_train_test(test_size: float = 0.2, random_state: int = 42):
    """Full prep pipeline -> X_train, X_test, y_train, y_test."""
    df = encode(engineer_features(load_data()))
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
