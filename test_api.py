import json
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

import predictor
from artifacts import load_bundle
from features import BNPL_FEATURES
from main import app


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


CARD = {
    "user_id": "card_001",
    "credit_limit": 120000,
    "repayment_status": [0, 0, -1, -2, 0, 0],
    "bill_amounts": [12500, 13000, 11400, 9600, 8200, 10300],
    "payment_amounts": [6000, 4500, 5700, 3500, 3800, 5100],
}


@pytest.fixture
def client():
    with TestClient(app) as api:
        yield api


def test_startup_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with TestClient(app) as api:
        response = api.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["model_version"].startswith("bnpl-")
    assert response.json()["card_model_version"].startswith("card_default-")


def test_missing_bundle_prevents_readiness(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="Cannot load bnpl model bundle"):
        with TestClient(app):
            pytest.fail("startup must fail without the model")


def test_incompatible_bundle_is_rejected_before_deserialization(tmp_path):
    path = tmp_path / "bnpl.zip"
    with ZipFile(predictor.MODEL_DIR / "bnpl.zip") as bundle:
        metadata = json.loads(bundle.read("metadata.json"))
    metadata["dependencies"]["scikit-learn"] = "0.0"
    with ZipFile(path, mode="w") as bundle:
        bundle.writestr("metadata.json", json.dumps(metadata))
        bundle.writestr("model.joblib", b"invalid estimator")
    with pytest.raises(RuntimeError, match="scikit-learn version mismatch"):
        load_bundle(path, "bnpl", BNPL_FEATURES)


def test_scoring(client):
    good = client.post("/predict", json=GOOD_USER)
    risky = client.post("/predict", json=RISKY_USER)
    assert good.status_code == risky.status_code == 200
    assert 0 <= good.json()["risk_score"] < risky.json()["risk_score"] <= 1
    assert good.json()["decision"] == "APPROVED"
    assert risky.json()["decision"] == "REJECTED"
    assert risky.json()["credit_limit_mad"] is None


def test_no_offer_with_zero_income(client):
    response = client.post("/predict", json={**GOOD_USER, "income_mad": 0})
    assert response.status_code == 200
    assert response.json()["credit_limit_mad"] is None


@pytest.mark.parametrize("updates", [
    {"income_mad": -1},
    {"age": 15},
    {"bureau_risk_tier": 8},
    {"late_payments": 11},
    {"order_amount_mad": "Infinity"},
])
def test_validation(client, updates):
    response = client.post("/predict", json={**GOOD_USER, **updates})
    assert response.status_code == 422


def test_nonfinite_json_number_returns_validation_error(client):
    body = json.dumps({**GOOD_USER, "income_mad": float("nan")})
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_batch_matches_individual_inference(client):
    batch = client.post("/predict/batch", json=[GOOD_USER, RISKY_USER])
    assert batch.status_code == 200
    assert [row["user_id"] for row in batch.json()] == [GOOD_USER["user_id"], RISKY_USER["user_id"]]
    for row, request in zip(batch.json(), [GOOD_USER, RISKY_USER], strict=True):
        single = client.post("/predict", json=request).json()
        assert {**row, "latency_ms": single["latency_ms"]} == single


def test_batch_bounds(client):
    assert client.post("/predict/batch", json=[]).json() == []
    assert client.post("/predict/batch", json=[GOOD_USER] * 100).status_code == 200
    assert client.post("/predict/batch", json=[GOOD_USER] * 101).status_code == 400


def test_card_benchmark(client):
    regular = client.post("/predict/card-default", json=CARD)
    delinquent = client.post("/predict/card-default", json={**CARD, "repayment_status": [3, 2, 2, 2, 1, 1]})
    assert regular.status_code == delinquent.status_code == 200
    assert 0 <= regular.json()["default_probability"] < delinquent.json()["default_probability"] <= 1
    assert regular.json()["model_version"] == client.get("/health").json()["card_model_version"]
    invalid = client.post("/predict/card-default", json={**CARD, "bill_amounts": [10]})
    assert invalid.status_code == 422
