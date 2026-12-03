import argparse
import hashlib
import io
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from artifacts import MODEL_DIR, save_bundle
from features import BNPL_FIELDS, BNPL_FEATURES, CARD_FEATURES, bnpl_features, card_features
from generate_data import generate_dataset

SEED = 42
UCI_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
UCI_SHA256 = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
UCI_DOI = "https://doi.org/10.24432/C55S3H"


def load_card_data(archive_path: Path | None):
    if archive_path is None:
        with urlopen(UCI_URL, timeout=60) as response:
            archive = response.read()
    else:
        archive = archive_path.read_bytes()
    if hashlib.sha256(archive).hexdigest() != UCI_SHA256:
        raise ValueError("UCI download checksum mismatch")

    with ZipFile(io.BytesIO(archive)) as source:
        with source.open("default of credit card clients.xls") as sheet:
            raw = pd.read_excel(io.BytesIO(sheet.read()), header=1, engine="calamine")

    accounts = [
        {
            "credit_limit": row["LIMIT_BAL"],
            "repayment_status": [row["PAY_0"], *(row[f"PAY_{i}"] for i in range(2, 7))],
            "bill_amounts": [row[f"BILL_AMT{i}"] for i in range(1, 7)],
            "payment_amounts": [row[f"PAY_AMT{i}"] for i in range(1, 7)],
        }
        for row in raw.to_dict("records")
    ]
    return card_features(accounts), raw["default payment next month"]


def load_bnpl_data(path: Path | None):
    raw = pd.read_csv(path) if path else generate_dataset()
    for name in (*BNPL_FIELDS, "defaulted"):
        raw[name] = pd.to_numeric(raw[name], errors="raise")
    data = raw.loc[:, list(BNPL_FIELDS)]
    if not np.isfinite(data).all().all() or data.lt(0).any().any():
        raise ValueError("BNPL inputs must contain finite, nonnegative values")
    if (
        raw["order_amount_mad"].le(0).any()
        or not raw["bureau_risk_tier"].isin(range(1, 6)).all()
        or raw["debt_to_income"].gt(1).any()
        or raw["late_payments"].gt(raw["previous_orders"]).any()
        or not raw["defaulted"].isin([0, 1]).all()
    ):
        raise ValueError("BNPL data contains invalid scoring inputs or default labels")
    return bnpl_features(raw), raw["defaulted"].astype(int)


def evaluate(y_true, probabilities) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
    }


def train_model(features, labels, monotonic_constraints=None):
    X_dev, X_test, y_dev, y_test = train_test_split(
        features, labels, test_size=0.20, stratify=labels, random_state=SEED,
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED,
    )
    candidates = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=180, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=2,
            early_stopping=False, monotonic_cst=monotonic_constraints, random_state=SEED,
        ),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    with threadpool_limits(limits=1):
        scores = {
            name: float(cross_val_score(candidate, X_train, y_train, cv=folds, scoring="roc_auc").mean())
            for name, candidate in candidates.items()
        }
        winner = max(scores, key=scores.get)
        fitted = candidates[winner].fit(X_train, y_train)
        model = CalibratedClassifierCV(FrozenEstimator(fitted), method="sigmoid")
        model.fit(X_cal, y_cal)
        metrics = evaluate(y_test, model.predict_proba(X_test)[:, 1])

    report = {
        "estimator": winner,
        "selection_cv_roc_auc": scores,
        "holdout": metrics,
        "split_rows": {"train": len(y_train), "calibration": len(y_cal), "test": len(y_test)},
        "test_default_rate": float(y_test.mean()),
    }
    return model, report


def main():
    parser = argparse.ArgumentParser(description="Train and package the two credit risk models")
    parser.add_argument("--bnpl-csv", type=Path, help="Labeled BNPL observations using the API feature schema")
    parser.add_argument("--card-archive", type=Path, help="Local UCI ZIP, or download the verified public archive")
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()

    bnpl_X, bnpl_y = load_bnpl_data(args.bnpl_csv)
    card_X, card_y = load_card_data(args.card_archive)
    bnpl_constraints = {
        "order_to_income": 1, "bureau_risk_tier": 1, "debt_to_income": 1,
        "late_payments": 1, "late_payment_rate": 1,
    }
    card_constraints = {name: 1 for name in CARD_FEATURES[:4]}
    bnpl_model, bnpl_report = train_model(bnpl_X, bnpl_y, bnpl_constraints)
    card_model, card_report = train_model(card_X, card_y, card_constraints)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    bnpl_source = {"name": "Atlas BNPL simulation", "synthetic": True}
    if args.bnpl_csv:
        with args.bnpl_csv.open("rb") as source_file:
            bnpl_source = {"name": "Provided BNPL CSV", "sha256": hashlib.file_digest(source_file, "sha256").hexdigest()}

    for purpose, model, report, features, source in (
        ("bnpl", bnpl_model, bnpl_report, BNPL_FEATURES, bnpl_source),
        ("card_default", card_model, card_report, CARD_FEATURES, {
            "name": "Default of Credit Card Clients, I-Cheng Yeh (2009)",
            "doi": UCI_DOI,
            "license": "CC BY 4.0",
            "sha256": UCI_SHA256,
            "market": "Taiwan",
            "observation_period": "April to September 2005",
            "target": "Default payment next month",
        }),
    ):
        metadata = {
            **report, "version": f"{purpose}-{stamp}", "purpose": purpose,
            "features": features, "source": source,
        }
        save_bundle(args.output_dir / f"{purpose}.zip", model, metadata)
        print(f"{purpose}: {report}", flush=True)


if __name__ == "__main__":
    main()
