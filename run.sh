#!/usr/bin/env bash
# Train the salary model if needed, then launch the prediction app.
set -e
cd "$(dirname "$0")"
if [ ! -f models/salary_model.joblib ]; then
    echo "No trained model found - training first..."
    python3 src/train.py
fi
python3 -m streamlit run streamlit_app/app.py
