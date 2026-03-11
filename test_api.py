import pytest
from fastapi.testclient import TestClient
import sys
import types

mock_predictor = types.ModuleType("predictor")

class MockPredictor:
    version = "test_v1"
    model   = True

    def predict(self, data):
        tier  = data.get("bureau_risk_tier", 3)
        score = 0.15 if tier <= 2 else 0.70
        decision = "REJECTED" if score >= 0.55 else ("REVIEW" if score >= 0.40 else "APPROVED")
        return {
            "risk_score":       score,
            "decision":         decision,
            "credit_limit_mad": 5000.0 if decision != "REJECTED" else None,
            "reason_codes":     [],
            "model_version":    "test_v1",
        }

mock_predictor.get_predictor      = lambda: MockPredictor()
mock_predictor.CreditRiskPredictor = MockPredictor
sys.modules["predictor"] = mock_predictor

from main import app
client = TestClient(app)

GOOD_USER = {
    "user_id": "usr_bon",
    "age": 35,
    "income_mad": 9500.0,
    "employment_status": "salarie_prive",
    "city": "Casablanca",
    "order_amount_mad": 2500.0,
    "bureau_risk_tier": 2,
    "debt_to_income": 0.15,
    "previous_orders": 10,
    "late_payments": 0,
    "num_open_accounts": 2,
    "account_age_days": 730,
    "has_cnss": 1,
    "phone_verified": 1,
}

RISKY_USER = {
    "user_id": "usr_risque",
    "age": 22,
    "income_mad": 2500.0,
    "employment_status": "informel",
    "city": "Safi",
    "order_amount_mad": 8000.0,
    "bureau_risk_tier": 5,
    "debt_to_income": 0.72,
    "previous_orders": 3,
    "late_payments": 2,
    "num_open_accounts": 4,
    "account_age_days": 30,
    "has_cnss": 0,
    "phone_verified": 0,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_good_user():
    r = client.post("/predict", json=GOOD_USER)
    assert r.status_code == 200
    assert r.json()["decision"] in ("APPROVED", "REVIEW")


def test_predict_risky_user():
    r = client.post("/predict", json=RISKY_USER)
    assert r.status_code == 200
    assert r.json()["decision"] == "REJECTED"


def test_validation():
    bad_income = {**GOOD_USER, "income_mad": -1}
    assert client.post("/predict", json=bad_income).status_code == 422
    
    bad_age = {**GOOD_USER, "age": 15}
    assert client.post("/predict", json=bad_age).status_code == 422
    
    bad_tier = {**GOOD_USER, "bureau_risk_tier": 8}
    assert client.post("/predict", json=bad_tier).status_code == 422


def test_batch():
    r = client.post("/predict/batch", json=[GOOD_USER, RISKY_USER])
    assert r.status_code == 200
    assert len(r.json()) == 2
