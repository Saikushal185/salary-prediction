"""Train and compare salary regression models; saves the best one for the app.

Run from the project root:
    python src/train.py
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from data_prep import get_train_test
from eda import run_eda
from fairness import run_audit
from intervals import evaluate_calibration, fit_quantile_models

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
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


def plot_feature_importance(model, feature_names, name: str) -> None:
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=feature_names)
    else:
        imp = pd.Series(abs(model.coef_), index=feature_names)
    imp = imp.nlargest(15).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.plot(kind="barh", color="seagreen", ax=ax)
    ax.set_title(f"Top 15 Features — {name}")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"feature_importance_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    run_eda()
    X_train, X_test, y_train, y_test = get_train_test()

    results = {}
    fitted = {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)
        fitted[name] = model
        plot_feature_importance(model, X_train.columns, name)

    comparison = pd.DataFrame(results).T.round(3)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv")
    print("\nModel comparison:\n")
    print(comparison.to_string())

    # --- Prediction intervals: fit 10th/50th/90th-percentile quantile models
    # and verify their 80% interval is actually calibrated on held-out data.
    quantile_models = fit_quantile_models(X_train, y_train)
    evaluate_calibration(quantile_models, X_test, y_test)

    # --- Fairness audit: reconstruct raw Gender from the one-hot column
    # (drop_first=True keeps Gender_Male; absence => Female) and audit the best
    # point model for error parity and counterfactual pay gap.
    best_name = comparison["RMSE"].idxmin()
    raw_test = pd.DataFrame(index=X_test.index)
    raw_test["Gender"] = ["Male" if v == 1 else "Female" for v in X_test["Gender_Male"]]
    run_audit(fitted[best_name], X_test, y_test, raw_test)

    # Persist the best point model + quantile models + training column order,
    # which the Streamlit app needs to encode user input identically.
    joblib.dump(
        {
            "model": fitted[best_name],
            "quantile_models": quantile_models,
            "columns": list(X_train.columns),
            "name": best_name,
        },
        MODELS_DIR / "salary_model.joblib",
    )
    print(f"\nBest model ({best_name}) + quantile interval models saved to models/salary_model.joblib")


if __name__ == "__main__":
    main()
