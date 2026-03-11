# Credit Risk Service

Machine learning credit-risk scoring service for BNPL-style transactions in the Moroccan market.

It includes:

- synthetic dataset generation
- model training and evaluation
- saved model artifacts
- FastAPI prediction endpoints
- business decision rules on top of the model score

## Overview

This project reads a CSV dataset, engineers risk features, trains multiple classifiers, selects the best model by test AUC, saves the winning pipeline, and exposes it through an API.

Current saved metadata:

- best model: `logistic_regression`
- test AUC: `0.8839`
- market: `morocco`
- currency: `MAD`

## End-to-End Workflow

```mermaid
flowchart LR
    A[generate_data.py<br/>Build synthetic dataset] --> B[data/credit_data.csv]
    B --> C[train.py<br/>Load CSV]
    C --> D[Feature engineering<br/>ratios, flags, tiers]
    D --> E[Train/test split<br/>80/20 stratified]
    E --> F[Preprocessing<br/>StandardScaler + OrdinalEncoder]
    F --> G[Train models<br/>LogReg / RF / GB / optional XGBoost]
    G --> H[Evaluate<br/>CV AUC + Test AUC + AP + F1]
    H --> I[Select best pipeline]
    I --> J[models/credit_model.pkl]
    I --> K[models/feature_meta.json]
    I --> L[models/eval_*.json]
    J --> M[predictor.py<br/>Load saved model]
    K --> M
    M --> N[main.py FastAPI]
    N --> O[/predict and /predict/batch]
```

## Training Workflow

```mermaid
flowchart TD
    A[Load CSV with pandas] --> B[Inspect size, default rate, missing values]
    B --> C[Create engineered features]
    C --> D[Build X and y]
    D --> E[Split data with stratify=y]
    E --> F[Create ColumnTransformer]
    F --> G[Wrap preprocessor + classifier in Pipeline]
    G --> H[5-fold stratified cross-validation]
    H --> I[Fit on full training set]
    I --> J[Predict on holdout test set]
    J --> K[Compute metrics]
    K --> L{Best test AUC?}
    L -->|Yes| M[Save model and metadata]
```

## Prediction Workflow

```mermaid
flowchart TD
    A[API request] --> B[schemas.py validation]
    B --> C[predictor.py]
    C --> D[Remove non-feature field user_id]
    D --> E[Recreate engineered features]
    E --> F[Reorder columns using feature_meta.json]
    F --> G[predict_proba]
    G --> H{risk_score}
    H -->|>= 0.55| I[REJECTED]
    H -->|0.40 to < 0.55| J[REVIEW]
    H -->|< 0.40| K[APPROVED]
    J --> L[Compute credit limit]
    K --> L
    I --> M[Generate reason codes]
    L --> M
    M --> N[JSON response]
```

## Architecture

```mermaid
flowchart LR
    subgraph Data
        A[data/credit_data.csv]
        B[generate_data.py]
    end

    subgraph Training
        C[train.py]
        D[models/credit_model.pkl]
        E[models/feature_meta.json]
        F[models/eval_*.json]
    end

    subgraph Serving
        G[predictor.py]
        H[schemas.py]
        I[main.py]
        J[FastAPI endpoints]
    end

    B --> A
    A --> C
    C --> D
    C --> E
    C --> F
    D --> G
    E --> G
    H --> I
    G --> I
    I --> J
```

## Data Schema

Raw CSV columns:

| Column | Type | Description |
|---|---|---|
| `age` | numeric | customer age |
| `income_mad` | numeric | monthly income |
| `order_amount_mad` | numeric | current order amount |
| `previous_orders` | numeric | historical BNPL order count |
| `late_payments` | numeric | number of late payments |
| `account_age_days` | numeric | account age |
| `bureau_risk_tier` | numeric | tier `1` low risk to `5` high risk |
| `debt_to_income` | numeric | debt burden ratio |
| `employment_status` | categorical | employment category |
| `city` | categorical | Moroccan city |
| `num_open_accounts` | numeric | current open accounts |
| `has_cnss` | binary | social coverage signal |
| `phone_verified` | binary | digital trust signal |
| `defaulted` | target | label to predict |

## Engineered Features

The training pipeline creates these derived features before fitting:

| Feature | Logic |
|---|---|
| `late_payment_rate` | `late_payments / (previous_orders + 1)` |
| `order_to_income` | `order_amount_mad / (income_mad + 1)` |
| `income_per_account` | `income_mad / (num_open_accounts + 1)` |
| `risk_tier_category` | bucketed version of `bureau_risk_tier` |
| `account_mature` | `1` if account age > 365 days |
| `high_debt` | `1` if debt-to-income > 0.4 |
| `formal_employment` | `1` for `fonctionnaire` or `salarie_prive` |
| `major_city` | `1` for Casablanca, Rabat, Tanger, Marrakech |

Final saved feature contract:

- 18 numeric features
- 3 categorical features
- 21 total input features

## Models Compared

`train.py` evaluates:

- Logistic Regression
- Random Forest
- Gradient Boosting
- XGBoost if installed and importable

Selection rule:

- winner = highest `test_auc`

Latest saved evaluation summary:

| Model | CV AUC | Test AUC | Avg Precision | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8721 | 0.8839 | 0.7643 | 0.6797 |
| Random Forest | 0.8637 | 0.8760 | 0.7449 | 0.6717 |
| Gradient Boosting | 0.8661 | 0.8744 | 0.7508 | 0.6299 |

## Business Decision Rules

The API does not return only a probability. It also applies product rules:

- `risk_score >= 0.55` -> `REJECTED`
- `0.40 <= risk_score < 0.55` -> `REVIEW`
- `risk_score < 0.40` -> `APPROVED`

If the result is `APPROVED` or `REVIEW`, the predictor computes a suggested credit limit:

- base limit = `30%` of monthly income
- limit is reduced by risk score
- final limit is clamped between `500 MAD` and `50,000 MAD`

Reason codes are also generated, for example:

- `TIER_RISQUE_ELEVE`
- `TAUX_ENDETTEMENT_ELEVE`
- `RETARDS_PAIEMENT_MULTIPLES`
- `SANS_EMPLOI`
- `EMPLOI_INFORMEL`
- `PROFIL_CREDIT_SOLIDE`

## Project Structure

```text
.
├── data/
│   └── credit_data.csv
├── models/
│   ├── credit_model.pkl
│   ├── feature_meta.json
│   └── eval_*.json
├── generate_data.py
├── train.py
├── predictor.py
├── schemas.py
├── main.py
├── test_api.py
└── doc.html
```

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Pipeline

### 1. Generate the dataset

```bash
python generate_data.py
```

### 2. Train the model

```bash
python train.py
```

Artifacts will be written to `models/`.

### 3. Start the API

```bash
uvicorn main:app --reload
```

### 4. Open API docs

Visit:

```text
http://127.0.0.1:8000/docs
```

## Example Prediction Request

```json
{
  "user_id": "usr_001",
  "age": 30,
  "income_mad": 8500.0,
  "employment_status": "salarie_prive",
  "city": "Casablanca",
  "order_amount_mad": 3500.0,
  "bureau_risk_tier": 2,
  "debt_to_income": 0.25,
  "previous_orders": 6,
  "late_payments": 1,
  "num_open_accounts": 2,
  "account_age_days": 400,
  "has_cnss": 1,
  "phone_verified": 1
}
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | service and model health |
| `POST` | `/predict` | single prediction |
| `POST` | `/predict/batch` | batch prediction up to 100 users |
| `GET` | `/docs` | Swagger UI |

## Testing

```bash
pytest
```

## Important Notes

- the dataset in this repo is synthetic
- the model learns from generated labels, not real production repayment data
- training and prediction stay aligned through `feature_meta.json`
- `train.py` imports calibration utilities, but the current training flow does not apply a real calibration step

## Additional Documentation

For a more visual step-by-step explanation, see:

- `doc.html`
