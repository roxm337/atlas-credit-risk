import joblib
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

MODEL_PATH = Path("models/credit_model.pkl")
META_PATH  = Path("models/feature_meta.json")

REJECT_THRESHOLD  = 0.55
REVIEW_THRESHOLD  = 0.40
MAX_CREDIT_LIMIT_MAD  = 50_000.0
MIN_CREDIT_LIMIT_MAD  = 500.0


class CreditRiskPredictor:
    def __init__(self):
        self.model        = None
        self.feature_meta = None
        self.version      = "unknown"
        self._load()

    def _load(self):
        if not MODEL_PATH.exists():
            print(f"Model not found at {MODEL_PATH}")
            return
        self.model = joblib.load(MODEL_PATH)
        with open(META_PATH) as f:
            self.feature_meta = json.load(f)
        self.version = self.feature_meta.get("trained_at", "v1")
        print(f"Model: {self.version} | AUC: {self.feature_meta.get('test_auc', 0):.4f} | Market: {self.feature_meta.get('market')}")

    def _engineer_features(self, raw: dict) -> pd.DataFrame:
        df = pd.DataFrame([raw])
        df["late_payment_rate"]  = df["late_payments"] / (df["previous_orders"] + 1)
        df["order_to_income"]    = df["order_amount_mad"] / (df["income_mad"] + 1)
        df["income_per_account"] = df["income_mad"] / (df["num_open_accounts"] + 1)
        df["risk_tier_category"] = pd.cut(
            df["bureau_risk_tier"],
            bins=[0, 1, 2, 3, 4, 5],
            labels=["tres_faible", "faible", "moyen", "eleve", "tres_eleve"]
        ).astype(str)
        df["account_mature"]     = (df["account_age_days"] > 365).astype(int)
        df["high_debt"]          = (df["debt_to_income"] > 0.4).astype(int)
        df["formal_employment"]  = df["employment_status"].isin(["fonctionnaire", "salarie_prive"]).astype(int)
        major_cities = ["Casablanca", "Rabat", "Tanger", "Marrakech"]
        df["major_city"]         = df["city"].isin(major_cities).astype(int)
        return df[self.feature_meta["all_features"]]

    def _compute_credit_limit(self, income_mad: float, risk_score: float) -> float:
        base  = income_mad * 0.30
        scale = max(0.0, 1.0 - risk_score * 2)
        limit = base * scale
        return round(max(MIN_CREDIT_LIMIT_MAD, min(MAX_CREDIT_LIMIT_MAD, limit)), 2)

    def _reason_codes(self, raw: dict, risk_score: float) -> list[str]:
        codes = []
        if raw["bureau_risk_tier"] >= 4:
            codes.append("HIGH_RISK_TIER")
        if raw["debt_to_income"] > 0.4:
            codes.append("HIGH_DEBT_TO_INCOME")
        if raw["late_payments"] > 2:
            codes.append("MULTIPLE_LATE_PAYMENTS")
        if raw["account_age_days"] < 90:
            codes.append("RECENT_ACCOUNT")
        if raw["employment_status"] == "sans_emploi":
            codes.append("UNEMPLOYED")
        if raw["employment_status"] == "informel":
            codes.append("INFORMAL_EMPLOYMENT")
        if raw.get("has_cnss", 0) == 0:
            codes.append("NO_SOCIAL_SECURITY_COVERAGE")
        if raw["order_amount_mad"] / (raw["income_mad"] + 1) > 0.5:
            codes.append("HIGH_ORDER_AMOUNT")
        if raw.get("phone_verified", 0) == 0:
            codes.append("PHONE_NOT_VERIFIED")
        if not codes and risk_score < 0.2:
            codes.append("SOLID_CREDIT_PROFILE")
        return codes

    def predict(self, request_data: dict) -> dict:
        raw = {k: v for k, v in request_data.items() if k != "user_id"}
        X = self._engineer_features(raw)
        risk_score = float(self.model.predict_proba(X)[0][1])

        if risk_score >= REJECT_THRESHOLD:
            decision, credit_limit_mad = "REJECTED", None
        elif risk_score >= REVIEW_THRESHOLD:
            decision, credit_limit_mad = "REVIEW", self._compute_credit_limit(raw["income_mad"], risk_score)
        else:
            decision, credit_limit_mad = "APPROVED", self._compute_credit_limit(raw["income_mad"], risk_score)

        return {
            "risk_score":       round(risk_score, 4),
            "decision":         decision,
            "credit_limit_mad": credit_limit_mad,
            "reason_codes":     self._reason_codes(raw, risk_score),
            "model_version":    self.version,
        }


_predictor: CreditRiskPredictor | None = None


def get_predictor() -> CreditRiskPredictor:
    global _predictor
    if _predictor is None:
        _predictor = CreditRiskPredictor()
    return _predictor
