"""Quantile-regression prediction intervals for salary.

A point estimate ("$5,400/mo") implies a confidence the model doesn't have.
We instead fit three gradient-boosted quantile regressors (10th / 50th / 90th
percentile) so the app can report an **80% prediction interval** — a range that
should contain the true salary 80% of the time.

We then *check that claim*: on held-out data we measure empirical coverage
(does the 80% interval actually capture ~80% of true salaries?) and mean
interval width. An interval is only useful if it's calibrated.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"

QUANTILES = {"lower": 0.1, "median": 0.5, "upper": 0.9}


def fit_quantile_models(X_train, y_train) -> dict:
    models = {}
    for key, alpha in QUANTILES.items():
        m = GradientBoostingRegressor(
            loss="quantile", alpha=alpha,
            n_estimators=400, max_depth=3, learning_rate=0.05, random_state=42,
        )
        m.fit(X_train, y_train)
        models[key] = m
    return models


def predict_interval(models: dict, X) -> pd.DataFrame:
    """Return lower/median/upper predictions, enforcing monotonicity."""
    lo = models["lower"].predict(X)
    md = models["median"].predict(X)
    hi = models["upper"].predict(X)
    # Quantile crossing can happen; sort each row so lo<=md<=hi.
    stacked = np.sort(np.vstack([lo, md, hi]).T, axis=1)
    return pd.DataFrame(stacked, columns=["lower", "median", "upper"], index=getattr(X, "index", None))


def evaluate_calibration(models: dict, X_test, y_test) -> dict:
    pred = predict_interval(models, X_test)
    y = np.asarray(y_test)
    covered = (y >= pred["lower"].values) & (y <= pred["upper"].values)
    result = {
        "nominal_coverage": QUANTILES["upper"] - QUANTILES["lower"],  # 0.80
        "empirical_coverage": float(covered.mean()),
        "mean_interval_width_usd": float((pred["upper"] - pred["lower"]).mean()),
        "median_interval_width_usd": float((pred["upper"] - pred["lower"]).median()),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame([result]).to_csv(REPORTS_DIR / "interval_calibration.csv", index=False)
    print(
        f"\nPrediction intervals — nominal 80% coverage, empirical "
        f"{result['empirical_coverage']:.1%}; mean width "
        f"${result['mean_interval_width_usd']:,.0f}."
    )
    return result
