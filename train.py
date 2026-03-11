import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, classification_report, average_precision_score, f1_score

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


DATA_PATH   = Path("data/credit_data.csv")
MODEL_DIR   = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

NUMERIC_FEATURES = [
    "age", "income_mad", "order_amount_mad", "previous_orders",
    "late_payments", "account_age_days", "bureau_risk_tier",
    "debt_to_income", "num_open_accounts",
    "has_cnss", "phone_verified",
]
CATEGORICAL_FEATURES = ["employment_status", "city"]
TARGET = "defaulted"
TEST_SIZE    = 0.20
RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} rows. Default rate: {df[TARGET].mean():.2%}")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["late_payment_rate"]   = df["late_payments"] / (df["previous_orders"] + 1)
    df["order_to_income"]     = df["order_amount_mad"] / (df["income_mad"] + 1)
    df["income_per_account"]  = df["income_mad"] / (df["num_open_accounts"] + 1)
    df["risk_tier_category"] = pd.cut(
        df["bureau_risk_tier"],
        bins=[0, 1, 2, 3, 4, 5],
        labels=["tres_faible", "faible", "moyen", "eleve", "tres_eleve"]
    ).astype(str)
    df["account_mature"] = (df["account_age_days"] > 365).astype(int)
    df["high_debt"] = (df["debt_to_income"] > 0.4).astype(int)
    df["formal_employment"] = df["employment_status"].isin(["fonctionnaire", "salarie_prive"]).astype(int)
    
    major_cities = ["Casablanca", "Rabat", "Tanger", "Marrakech"]
    df["major_city"] = df["city"].isin(major_cities).astype(int)
    return df


def build_preprocessor(numeric_cols, categorical_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical_cols),
    ])


def get_models():
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=20, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, min_samples_leaf=20, subsample=0.8, random_state=RANDOM_STATE),
    }
    if XGBOOST_AVAILABLE:
        models["xgboost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5, min_child_weight=20,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=5, random_state=RANDOM_STATE, eval_metric="auc", verbosity=0
        )
    return models


def evaluate_model(name, pipeline, X_train, y_train, X_test, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    
    pipeline.fit(X_train, y_train)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)
    
    auc = roc_auc_score(y_test, y_proba)
    print(f"[{name.upper()}] Test AUC: {auc:.4f} | CV AUC: {cv_scores.mean():.4f}")
    
    return {
        "model": pipeline,
        "name": name,
        "cv_auc_mean": cv_scores.mean(),
        "test_auc": auc,
        "avg_precision": average_precision_score(y_test, y_proba),
        "f1": f1_score(y_test, y_pred),
    }


def run_training():
    df = load_data()
    df = feature_engineering(df)

    numeric_all = NUMERIC_FEATURES + ["late_payment_rate", "order_to_income", "income_per_account", "account_mature", "high_debt", "formal_employment", "major_city"]
    categorical_all = CATEGORICAL_FEATURES + ["risk_tier_category"]

    X = df[numeric_all + categorical_all]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    preprocessor = build_preprocessor(numeric_all, categorical_all)

    results = []
    for name, clf in get_models().items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        results.append(evaluate_model(name, pipeline, X_train, y_train, X_test, y_test))

    best = max(results, key=lambda r: r["test_auc"])
    print(f"Best Model: {best['name']} (AUC={best['test_auc']:.4f})")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    joblib.dump(best["model"], MODEL_DIR / "credit_model.pkl")

    meta = {
        "numeric_features": numeric_all,
        "categorical_features": categorical_all,
        "all_features": numeric_all + categorical_all,
        "test_auc": best["test_auc"],
        "trained_at": timestamp,
        "market": "morocco",
    }
    with open(MODEL_DIR / "feature_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    
    print("Training Complete. Model Saved.")
    return best["model"], meta


if __name__ == "__main__":
    run_training()
