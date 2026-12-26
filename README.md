# Student Performance Prediction System (Streamlit + ML)

An interactive machine learning web application built with **Streamlit**, **scikit-learn**, and **Plotly** to predict student exam scores (`total_score`, 0–100) and letter grades (`A`, `B`, `C`, `D`, `F`) from:

- `weekly_self_study_hours` (0–40 hrs/week)
- `attendance_percentage` (50–100%)
- `class_participation` (0–10)

## Features

1. **Single Predictor** — Live score & grade prediction with 80% empirical prediction interval, cohort percentile rank, score gauge, grade probability chart, quick persona presets, next-grade study-hour recommendation, and an interactive What-If curve.
2. **Batch Prediction** — Score uploaded `.csv` / `.xlsx` rosters or click **Load 25 Demo Students**, filter by risk level, preview grade distribution, and download predictions as CSV or Excel.
3. **Model Performance** — Leakage-free 80/20 stratified train/test split plus 5-fold cross-validation across **6 regression models** and **4 classification models**, complete with Actual vs. Predicted scatter, Residual histogram, Confusion Matrix, and Permutation Feature Importance.
4. **Data Explorer** — Interactive filters, Study Hours vs. Score scatter plot, Grade distribution, Feature correlation matrix, feature box plots by grade, and CSV export.
5. **Custom Dataset Retraining** — Upload a new `.xlsx` or `.csv` dataset from the sidebar to validate and retrain all 10 models live.

## Project Structure

```text
student_performance_app/
├── .streamlit/config.toml         # Custom light academic theme
├── data/student_data.xlsx         # Source dataset (6,668 records)
├── models/student_ml_bundle.joblib# Pre-trained model bundle & diagnostics
├── ml_pipeline.py                 # Training, evaluation, and inference logic
├── app.py                         # Multi-tab Streamlit dashboard
└── requirements.txt               # Python dependencies
```

## Run Locally

```bash
cd student_performance_app
source .venv/bin/activate          # Or create a venv and run: pip install -r requirements.txt
python ml_pipeline.py              # Optional: retrains and refreshes models/student_ml_bundle.joblib
streamlit run app.py
```

## Model Benchmarks (Default Dataset: 6,668 Rows)

- **Best Regressor:** Gradient Boosting — Test R² `0.701`, 5-Fold CV R² `0.707`, MAE `6.18`, RMSE `8.41`
- **Best Classifier:** Random Forest — Test Accuracy `69.2%`, 5-Fold CV Accuracy `68.7%`, Weighted F1 `0.687`
- **Key Insight:** `weekly_self_study_hours` drives virtually all predictive signal (r = `+0.808`; study-hours-only GBR reaches R² `0.702`), while `attendance_percentage` (r = `-0.025`) and `class_participation` (r = `-0.021`) add negligible predictive lift in this dataset.
