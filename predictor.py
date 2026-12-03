import numpy as np
import pandas as pd

from artifacts import MODEL_DIR, load_bundle
from features import BNPL_FEATURES, CARD_FEATURES, bnpl_features, card_features

REJECT_THRESHOLD = 0.55
REVIEW_THRESHOLD = 0.40
MAX_CREDIT_LIMIT_MAD = 50_000.0
MIN_CREDIT_LIMIT_MAD = 500.0


def probabilities(model, features: pd.DataFrame) -> np.ndarray:
    scores = model.predict_proba(features)[:, 1]
    if not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
        raise ValueError("Model returned an invalid probability")
    return scores


def credit_limit(income_mad: float, score: float) -> float | None:
    limit = min(MAX_CREDIT_LIMIT_MAD, 0.30 * income_mad * max(0.0, 1.0 - 2 * score))
    return round(limit, 2) if limit >= MIN_CREDIT_LIMIT_MAD else None


def reason_codes(raw: dict, score: float) -> list[str]:
    signals = (
        (raw["bureau_risk_tier"] >= 4, "HIGH_RISK_TIER"),
        (raw["debt_to_income"] > 0.4, "HIGH_DEBT_TO_INCOME"),
        (raw["late_payments"] > 2, "MULTIPLE_LATE_PAYMENTS"),
        (raw["account_age_days"] < 90, "RECENT_ACCOUNT"),
        (raw["order_amount_mad"] / max(1, raw["income_mad"]) > 0.5, "HIGH_ORDER_AMOUNT"),
    )
    codes = [code for active, code in signals if active]
    if not codes and score < 0.2:
        codes.append("SOLID_CREDIT_PROFILE")
    return codes


class CreditRiskPredictor:
    def __init__(self):
        self.bnpl_model, bnpl_meta = load_bundle(MODEL_DIR / "bnpl.zip", "bnpl", BNPL_FEATURES)
        self.card_model, card_meta = load_bundle(MODEL_DIR / "card_default.zip", "card_default", CARD_FEATURES)
        for model, features in ((self.bnpl_model, BNPL_FEATURES), (self.card_model, CARD_FEATURES)):
            probabilities(model, pd.DataFrame([[0.0] * len(features)], columns=features))
        self.version = bnpl_meta["version"]
        self.card_version = card_meta["version"]

    def predict_batch(self, records: list[dict]) -> list[dict]:
        if not records:
            return []
        scores = probabilities(self.bnpl_model, bnpl_features(pd.DataFrame(records)))
        results = []
        for raw, probability in zip(records, scores, strict=True):
            score = round(float(probability), 4)
            decision = "APPROVED"
            if score >= REJECT_THRESHOLD:
                decision = "REJECTED"
            elif score >= REVIEW_THRESHOLD:
                decision = "REVIEW"

            results.append({
                "user_id": raw["user_id"],
                "risk_score": score,
                "decision": decision,
                "credit_limit_mad": None if decision == "REJECTED" else credit_limit(raw["income_mad"], score),
                "reason_codes": reason_codes(raw, score),
                "model_version": self.version,
            })
        return results

    def predict_card(self, record: dict) -> dict:
        score = probabilities(self.card_model, card_features([record]))[0]
        return {
            "user_id": record["user_id"],
            "default_probability": round(float(score), 4),
            "model_version": self.card_version,
        }
