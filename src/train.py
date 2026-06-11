"""Train and compare salary regression models.

Run from the project root:
    python src/train.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from data_prep import get_train_test
from eda import run_eda

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"


def build_models() -> dict:
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=12, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.05, random_state=42
        ),
    }


def evaluate(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "MAE": float(mean_absolute_error(y_test, pred)),
        "R2": float(r2_score(y_test, pred)),
    }


def main() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)

    run_eda()
    X_train, X_test, y_train, y_test = get_train_test()

    results = {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)

    comparison = pd.DataFrame(results).T.round(3)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv")
    print("\nModel comparison:\n")
    print(comparison.to_string())


if __name__ == "__main__":
    main()
