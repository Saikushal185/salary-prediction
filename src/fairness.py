"""Fairness audit for the salary model.

A salary model trained on historical pay can absorb and reproduce an existing
pay gap. This module measures two distinct things:

1. **Error parity** — is the model equally *accurate* across groups? Large MAE
   gaps mean one group's salaries are predicted less reliably.
2. **Outcome gap** — does the model *predict* systematically different pay for
   otherwise-similar people of different groups? We isolate the model's own
   contribution with a counterfactual flip: take each test employee, flip only
   the sensitive attribute, and measure how the prediction moves.

Results are written to reports/ as CSVs so they can be cited directly.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"


def error_parity(model, X_test, y_test, group_series) -> pd.DataFrame:
    """MAE and sample size per group of a sensitive attribute."""
    pred = model.predict(X_test)
    rows = []
    for g, mask in group_series.groupby(group_series).groups.items():
        idx = group_series.index.isin(mask)
        rows.append({
            "group": g,
            "n": int(idx.sum()),
            "MAE": float(mean_absolute_error(y_test[idx], pred[idx])),
            "actual_median_income": float(y_test[idx].median()),
            "pred_median_income": float(pd.Series(pred[idx]).median()),
        })
    return pd.DataFrame(rows)


def counterfactual_gap(model, X_test, columns, sensitive_prefix: str) -> dict:
    """Flip the one-hot sensitive columns and measure the prediction shift.

    For a binary attribute one-hot-encoded with drop_first=True there is a
    single indicator column (e.g. ``Gender_Male``). Flipping 0<->1 turns every
    test employee into their counterfactual opposite-group twin while holding
    all other features fixed, so the change in prediction is purely the model's
    sensitive-attribute effect — a clean estimate of disparate treatment.
    """
    sens_cols = [c for c in columns if c.startswith(sensitive_prefix)]
    if not sens_cols:
        return {}

    base = model.predict(X_test)
    flipped = X_test.copy()
    for c in sens_cols:
        flipped[c] = 1 - flipped[c]
    cf = model.predict(flipped)
    delta = cf - base  # predicted income if group were flipped, minus actual
    return {
        "sensitive_columns": sens_cols,
        "mean_abs_counterfactual_shift": float(abs(delta).mean()),
        "mean_signed_counterfactual_shift": float(delta.mean()),
    }


def run_audit(model, X_test, y_test, raw_test_df) -> None:
    """Run and persist the full fairness audit. ``raw_test_df`` carries the
    un-encoded sensitive columns (Gender) aligned to X_test's index."""
    REPORTS_DIR.mkdir(exist_ok=True)

    parity = error_parity(model, X_test, y_test, raw_test_df["Gender"])
    parity.to_csv(REPORTS_DIR / "fairness_error_parity.csv", index=False)

    cf = counterfactual_gap(model, X_test, list(X_test.columns), "Gender_")
    if cf:
        pd.DataFrame([{
            "mean_abs_counterfactual_shift_usd": cf["mean_abs_counterfactual_shift"],
            "mean_signed_shift_usd_male_vs_female": cf["mean_signed_counterfactual_shift"],
        }]).to_csv(REPORTS_DIR / "fairness_counterfactual.csv", index=False)

    print("\nFairness — error parity by gender:")
    print(parity.to_string(index=False))
    if cf:
        print(
            f"\nFairness — counterfactual gender flip: mean signed shift "
            f"${cf['mean_signed_counterfactual_shift']:,.0f} "
            f"(|shift| ${cf['mean_abs_counterfactual_shift']:,.0f}).\n"
            "A large nonzero signed shift means the model pays one gender more "
            "for identical attributes."
        )
