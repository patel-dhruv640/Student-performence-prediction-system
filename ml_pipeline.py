"""ML training, evaluation, and inference pipeline for Student Performance Prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "student_data.xlsx"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_BUNDLE_PATH = MODELS_DIR / "student_ml_bundle.joblib"

FEATURE_COLS = [
    "weekly_self_study_hours",
    "attendance_percentage",
    "class_participation",
]

FEATURE_LABELS = {
    "weekly_self_study_hours": "Weekly Self-Study Hours",
    "attendance_percentage": "Attendance (%)",
    "class_participation": "Class Participation (0–10)",
}

TARGET_REG = "total_score"
TARGET_CLS = "grade"

GRADE_ORDER = ["A", "B", "C", "D", "F"]

GRADE_THRESHOLDS = [
    ("A", 85.0, 100.0, "#059669", "#ECFDF5", "Distinction"),
    ("B", 70.0, 84.9, "#2563EB", "#EFF6FF", "Proficient"),
    ("C", 55.0, 69.9, "#D97706", "#FFFBEB", "Satisfactory"),
    ("D", 40.0, 54.9, "#EA580C", "#FFF7ED", "Needs Support"),
    ("F", 0.0, 39.9, "#DC2626", "#FEF2F2", "At Risk"),
]

GRADE_COLORS = {g: color for g, _, _, color, _, _ in GRADE_THRESHOLDS}
GRADE_BG_COLORS = {g: bg for g, _, _, _, bg, _ in GRADE_THRESHOLDS}
GRADE_STATUS = {g: status for g, _, _, _, _, status in GRADE_THRESHOLDS}

MIN_SCORE_FOR_GRADE = {"A": 85.0, "B": 70.0, "C": 55.0, "D": 40.0, "F": 0.0}


def score_to_grade(score: float) -> str:
    """Map a numeric total score (0–100) to a letter grade."""
    if score >= 85.0:
        return "A"
    if score >= 70.0:
        return "B"
    if score >= 55.0:
        return "C"
    if score >= 40.0:
        return "D"
    return "F"


def load_dataset(source: Path | str | Any = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and validate a student performance dataset from Excel or CSV."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        elif suffix == ".csv":
            df = pd.read_csv(path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Use .xlsx or .csv.")
    else:
        name = getattr(source, "name", "").lower()
        if name.endswith(".csv"):
            df = pd.read_csv(source)
        else:
            df = pd.read_excel(source)

    df.columns = [str(c).strip() for c in df.columns]
    required = FEATURE_COLS + [TARGET_REG]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    # Derive grade if not supplied in custom dataset
    if TARGET_CLS not in df.columns:
        df[TARGET_CLS] = df[TARGET_REG].apply(score_to_grade)
    else:
        df[TARGET_CLS] = df[TARGET_CLS].astype(str).str.strip().str.upper()

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required + [TARGET_CLS]).reset_index(drop=True)
    if len(df) < 50:
        raise ValueError("Dataset must contain at least 50 valid rows for reliable training.")

    if "student_id" not in df.columns:
        df.insert(0, "student_id", np.arange(1, len(df) + 1))

    return df


def _build_regressors(random_state: int = 42) -> dict[str, Any]:
    return {
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.05, random_state=random_state
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_depth=5, learning_rate=0.05, max_iter=200, random_state=random_state
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=random_state, n_jobs=-1
        ),
        "Polynomial Ridge (deg 2)": make_pipeline(
            StandardScaler(), PolynomialFeatures(degree=2), Ridge(alpha=1.0)
        ),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Linear Regression": LinearRegression(),
    }


def _build_classifiers(random_state: int = 42) -> dict[str, Any]:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05, random_state=random_state
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=5, learning_rate=0.05, max_iter=200, random_state=random_state
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=random_state)
        ),
    }


def train_pipeline(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    source_name: str = "student_data.xlsx",
) -> dict[str, Any]:
    """Train and rigorously evaluate regression and classification models."""
    X = df[FEATURE_COLS].copy()
    y_reg = df[TARGET_REG].astype(float).copy()
    y_cls = df[TARGET_CLS].astype(str).copy()

    # Use stratified split only if every class has at least 2 rows
    class_counts = y_cls.value_counts()
    stratify = y_cls if (class_counts.min() >= 2 and len(class_counts) > 1) else None

    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, y_reg, y_cls, test_size=test_size, random_state=random_state, stratify=stratify
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    min_cls = int(class_counts.min())
    skf_splits = max(2, min(5, min_cls))
    skf = StratifiedKFold(n_splits=skf_splits, shuffle=True, random_state=random_state)

    reg_models: dict[str, Any] = {}
    reg_metrics: list[dict[str, Any]] = []
    reg_diagnostics: dict[str, dict[str, Any]] = {}

    for name, model in _build_regressors(random_state).items():
        model.fit(X_train, yr_train)
        preds = np.clip(model.predict(X_test), 0.0, 100.0)
        residuals = yr_test.to_numpy() - preds

        cv_r2 = cross_val_score(model, X, y_reg, cv=kf, scoring="r2", n_jobs=-1)
        r2 = float(r2_score(yr_test, preds))
        mae = float(mean_absolute_error(yr_test, preds))
        rmse = float(root_mean_squared_error(yr_test, preds))

        perm = permutation_importance(
            model, X_test, yr_test, n_repeats=8, random_state=random_state, scoring="r2", n_jobs=-1
        )
        importances = {
            col: float(max(0.0, imp)) for col, imp in zip(FEATURE_COLS, perm.importances_mean)
        }

        reg_models[name] = model
        reg_metrics.append(
            {
                "Model": name,
                "R2": r2,
                "CV R2 Mean": float(cv_r2.mean()),
                "CV R2 Std": float(cv_r2.std()),
                "MAE": mae,
                "RMSE": rmse,
            }
        )
        reg_diagnostics[name] = {
            "y_true": yr_test.to_numpy(),
            "y_pred": preds,
            "residuals": residuals,
            "q10": float(np.quantile(residuals, 0.10)),
            "q90": float(np.quantile(residuals, 0.90)),
            "importances": importances,
        }

    reg_metrics_df = pd.DataFrame(reg_metrics).sort_values("R2", ascending=False).reset_index(drop=True)
    best_reg_name = str(reg_metrics_df.iloc[0]["Model"])

    # Study-hours-only benchmark for data science insight
    single_model = GradientBoostingRegressor(
        n_estimators=150, max_depth=4, learning_rate=0.05, random_state=random_state
    )
    single_model.fit(X_train[["weekly_self_study_hours"]], yr_train)
    single_preds = np.clip(single_model.predict(X_test[["weekly_self_study_hours"]]), 0.0, 100.0)
    study_only_metrics = {
        "R2": float(r2_score(yr_test, single_preds)),
        "MAE": float(mean_absolute_error(yr_test, single_preds)),
        "RMSE": float(root_mean_squared_error(yr_test, single_preds)),
    }

    # Classification models
    present_grades = [g for g in GRADE_ORDER if g in set(y_cls.unique())]
    cls_models: dict[str, Any] = {}
    cls_metrics: list[dict[str, Any]] = []
    cls_diagnostics: dict[str, dict[str, Any]] = {}

    for name, model in _build_classifiers(random_state).items():
        model.fit(X_train, yc_train)
        preds = model.predict(X_test)
        acc = float(accuracy_score(yc_test, preds))
        macro_f1 = float(f1_score(yc_test, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(yc_test, preds, average="weighted", zero_division=0))
        cv_acc = cross_val_score(model, X, y_cls, cv=skf, scoring="accuracy", n_jobs=-1)

        cm = confusion_matrix(yc_test, preds, labels=present_grades)
        perm = permutation_importance(
            model, X_test, yc_test, n_repeats=8, random_state=random_state, scoring="accuracy", n_jobs=-1
        )
        importances = {
            col: float(max(0.0, imp)) for col, imp in zip(FEATURE_COLS, perm.importances_mean)
        }

        cls_models[name] = model
        cls_metrics.append(
            {
                "Model": name,
                "Accuracy": acc,
                "CV Acc Mean": float(cv_acc.mean()),
                "CV Acc Std": float(cv_acc.std()),
                "Macro F1": macro_f1,
                "Weighted F1": weighted_f1,
            }
        )
        cls_diagnostics[name] = {
            "labels": present_grades,
            "confusion_matrix": cm,
            "classes": list(model.classes_),
            "importances": importances,
        }

    cls_metrics_df = (
        pd.DataFrame(cls_metrics).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    )
    best_cls_name = str(cls_metrics_df.iloc[0]["Model"])

    feature_stats = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": float(df[col].mean()),
            "median": float(df[col].median()),
            "std": float(df[col].std()),
        }
        for col in FEATURE_COLS
    }

    score_array = np.sort(df[TARGET_REG].to_numpy(dtype=float))
    grade_counts = {g: int((df[TARGET_CLS] == g).sum()) for g in GRADE_ORDER}

    bundle: dict[str, Any] = {
        "source_name": source_name,
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_size": test_size,
        "feature_cols": FEATURE_COLS,
        "reg_models": reg_models,
        "cls_models": cls_models,
        "reg_metrics": reg_metrics_df,
        "cls_metrics": cls_metrics_df,
        "best_reg_name": best_reg_name,
        "best_cls_name": best_cls_name,
        "reg_diagnostics": reg_diagnostics,
        "cls_diagnostics": cls_diagnostics,
        "study_only_metrics": study_only_metrics,
        "feature_stats": feature_stats,
        "score_array": score_array,
        "grade_counts": grade_counts,
        "pct_perfect": float((df[TARGET_REG] == 100.0).mean() * 100.0),
        "correlations": df[FEATURE_COLS + [TARGET_REG]].corr().round(4),
        "mean_score": float(df[TARGET_REG].mean()),
        "median_score": float(df[TARGET_REG].median()),
        "cv_cls_folds": skf_splits,
    }
    return bundle


def train_and_save(
    data_path: Path = DEFAULT_DATA_PATH,
    output_path: Path = DEFAULT_BUNDLE_PATH,
) -> dict[str, Any]:
    """Load default dataset, train models, and persist bundle to disk."""
    df = load_dataset(data_path)
    bundle = train_pipeline(df, source_name=data_path.name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    return bundle


def load_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    """Load saved bundle, training first if missing."""
    if not bundle_path.exists():
        return train_and_save(DEFAULT_DATA_PATH, bundle_path)
    return joblib.load(bundle_path)


def predict_student(
    bundle: dict[str, Any],
    reg_name: str,
    cls_name: str,
    study_hours: float,
    attendance: float,
    participation: float,
) -> dict[str, Any]:
    """Run regression + classification + what-if analysis for a single student."""
    X_in = pd.DataFrame(
        [
            {
                "weekly_self_study_hours": float(study_hours),
                "attendance_percentage": float(attendance),
                "class_participation": float(participation),
            }
        ]
    )

    reg_model = bundle["reg_models"][reg_name]
    cls_model = bundle["cls_models"][cls_name]
    diag = bundle["reg_diagnostics"][reg_name]

    pred_score = float(np.clip(reg_model.predict(X_in)[0], 0.0, 100.0))
    low_80 = float(np.clip(pred_score + diag["q10"], 0.0, 100.0))
    high_80 = float(np.clip(pred_score + diag["q90"], 0.0, 100.0))

    cls_grade = str(cls_model.predict(X_in)[0])
    score_grade = score_to_grade(pred_score)

    raw_probs = cls_model.predict_proba(X_in)[0]
    prob_map = {str(c): float(p) for c, p in zip(cls_model.classes_, raw_probs)}
    probs_ordered = {g: prob_map.get(g, 0.0) for g in GRADE_ORDER}

    # Cohort percentile rank based on historical total_score distribution
    scores = bundle["score_array"]
    percentile = float(np.searchsorted(scores, pred_score, side="right") / len(scores) * 100.0)

    # What-if curve across 0..40 study hours holding attendance & participation fixed
    grid_hours = np.linspace(0.0, 40.0, 81)
    X_grid = pd.DataFrame(
        {
            "weekly_self_study_hours": grid_hours,
            "attendance_percentage": np.full_like(grid_hours, float(attendance)),
            "class_participation": np.full_like(grid_hours, float(participation)),
        }
    )
    grid_preds = np.clip(reg_model.predict(X_grid), 0.0, 100.0)

    # Estimate minimum study hours needed to reach next grade tier
    next_grade = None
    hours_for_next = None
    if score_grade != "A":
        curr_idx = GRADE_ORDER.index(score_grade)
        next_grade = GRADE_ORDER[curr_idx - 1]
        target_score = MIN_SCORE_FOR_GRADE[next_grade]
        candidates = grid_hours[(grid_hours >= study_hours) & (grid_preds >= target_score)]
        if len(candidates) > 0:
            hours_for_next = float(candidates[0])

    return {
        "pred_score": pred_score,
        "low_80": low_80,
        "high_80": high_80,
        "score_grade": score_grade,
        "cls_grade": cls_grade,
        "probs": probs_ordered,
        "percentile": percentile,
        "grid_hours": grid_hours,
        "grid_preds": grid_preds,
        "next_grade": next_grade,
        "hours_for_next": hours_for_next,
    }


def predict_batch(
    bundle: dict[str, Any],
    reg_name: str,
    cls_name: str,
    df_input: pd.DataFrame,
) -> pd.DataFrame:
    """Generate predictions for a dataframe of students."""
    df_out = df_input.copy()
    df_out.columns = [str(c).strip() for c in df_out.columns]
    missing = [c for c in FEATURE_COLS if c not in df_out.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    X = df_out[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    valid_mask = X.notna().all(axis=1)
    if not valid_mask.any():
        raise ValueError("No valid rows found with numeric values for all three features.")

    df_out = df_out.loc[valid_mask].reset_index(drop=True)
    X = X.loc[valid_mask].reset_index(drop=True)

    if "student_id" not in df_out.columns:
        df_out.insert(0, "student_id", [f"STU-{i:03d}" for i in range(1, len(df_out) + 1)])

    reg_model = bundle["reg_models"][reg_name]
    cls_model = bundle["cls_models"][cls_name]

    pred_scores = np.clip(reg_model.predict(X), 0.0, 100.0)
    cls_grades = cls_model.predict(X)
    probs = cls_model.predict_proba(X)
    max_probs = probs.max(axis=1)

    df_out["predicted_score"] = np.round(pred_scores, 1)
    df_out["grade_from_score"] = [score_to_grade(s) for s in pred_scores]
    df_out["predicted_grade_cls"] = cls_grades
    df_out["cls_confidence_pct"] = np.round(max_probs * 100.0, 1)
    df_out["risk_level"] = [
        "High Risk" if s < 55.0 else ("Watch" if s < 70.0 else "On Track") for s in pred_scores
    ]
    return df_out


def make_demo_students() -> pd.DataFrame:
    """Create a realistic 25-student demo cohort for instant batch prediction testing."""
    rng = np.random.default_rng(2026)
    study = np.round(np.clip(rng.normal(14.0, 7.5, 25), 0.5, 36.0), 1)
    attendance = np.round(np.clip(rng.normal(84.0, 10.0, 25), 52.0, 100.0), 1)
    participation = np.round(np.clip(rng.normal(5.8, 2.0, 25), 0.5, 10.0), 1)
    return pd.DataFrame(
        {
            "student_id": [f"DEMO-{i:03d}" for i in range(1, 26)],
            "weekly_self_study_hours": study,
            "attendance_percentage": attendance,
            "class_participation": participation,
        }
    )


if __name__ == "__main__":
    print("Training Student Performance ML pipeline...")
    b = train_and_save()
    print(f"Saved bundle to {DEFAULT_BUNDLE_PATH}")
    print("\nBest Regressor:", b["best_reg_name"])
    print(b["reg_metrics"].to_string(index=False))
    print("\nBest Classifier:", b["best_cls_name"])
    print(b["cls_metrics"].to_string(index=False))
    print("\nStudy Hours Only (GBR):", b["study_only_metrics"])
