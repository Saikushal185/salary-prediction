# Employee Salary Prediction

Machine learning project predicting employee monthly income from the public **IBM HR Analytics** dataset (1,470 employees), with a Streamlit app for interactive predictions.

## Pipeline

1. **Cleaning** — duplicate removal, column selection, missing-value guard.
2. **EDA** — income distribution, income by job level/role, income vs experience, correlation heatmap (saved to `reports/`).
3. **Feature engineering** — `CompanyTenureRatio` (loyalty signal) and `PriorExperience` derived from career history.
4. **Models** — Linear Regression, Random Forest Regressor, XGBoost Regressor, compared on **RMSE, MAE and R²** (`reports/model_comparison.csv`).
5. **Feature importance** — top-15 plot per model in `reports/`.
6. **App** — the best model (lowest RMSE) is saved with its training column order; the Streamlit app encodes user input identically and predicts monthly + annual salary.

## Project structure

```
salary-prediction/
├── data/                # hr_employee_data.csv
├── src/
│   ├── data_prep.py     # cleaning, feature engineering, encoding, split
│   ├── eda.py           # exploratory plots
│   └── train.py         # training, evaluation, model export
├── models/              # salary_model.joblib (created by train.py)
├── streamlit_app/
│   └── app.py           # interactive prediction UI
├── reports/             # plots + model_comparison.csv
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python src/train.py                  # EDA + training + model export
streamlit run streamlit_app/app.py   # prediction app
```

## Notes

- Job level is by far the strongest salary predictor, followed by total working years and job role.
- Tree-based models comfortably beat Linear Regression on this dataset.

## Recent upgrades
- **Prediction intervals**: gradient-boosted quantile models give an 80% salary range, not a false-precision point estimate (empirical coverage ~81% on held-out data, `reports/interval_calibration.csv`).
- **Fairness audit**: error-parity by gender + a counterfactual gender-flip test isolate the model's own pay-gap contribution (signed shift ~$2 — effectively no direct gender effect). See `reports/fairness_*.csv`.
