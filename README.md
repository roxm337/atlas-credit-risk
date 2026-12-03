# Atlas Credit Risk

A FastAPI service with a Moroccan BNPL demo model and a benchmark for next-month credit card default. The BNPL model ships with simulated data. The benchmark uses historical repayment records from Taiwan and serves a probability without applying a lending policy.

## Start and verify

Use Python 3.14 and the committed dependency lock.

```sh
uv sync --locked
uv run --locked fastapi run --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for request examples. A successful `GET /health` reports `model_loaded: true` and the versions of both models.

```sh
uv run --locked pytest -q
docker build -t atlas-credit-risk .
docker run --rm -p 127.0.0.1:8000:8000 atlas-credit-risk
```

## FastAPI Cloud

Deploy from the repository root. FastAPI Cloud uses `pyproject.toml` and `uv.lock` and starts `main:app`. Include `models/bnpl.zip` and `models/card_default.zip` in the deployed commit. Both archives contain the fitted estimator, feature contract, evaluation metrics and the versions of the libraries used during training. Startup validates those versions and runs inference before the service becomes ready. Startup needs no training data, separate metadata file, or network access.

For a Git-connected app, deploy the commit containing the updated lockfile and both bundles. To deploy from the CLI, use `uv run --locked fastapi deploy` and select the existing app when prompted. After readiness verification, check the deployed health endpoint.

```sh
curl -fsS https://atlas-credit-risk.fastapicloud.dev/health
```

The former deployment crashed because `models/feature_meta.json` was ignored by Git. It also loaded a model trained with scikit-learn 1.8.0 under scikit-learn 1.9.1. The new bundles were trained under the locked runtime. When upgrading the model libraries, rebuild and validate both bundles with the updated lock. Regenerate the Docker requirements from the same lock.

```sh
uv export --locked --no-dev --no-emit-project --no-hashes --no-annotate --format requirements-txt --output-file requirements.txt
```

## Training and evaluation

```sh
uv sync --locked --group training
uv run --locked --group training python train.py
```

The training script generates 40,000 reproducible BNPL scenarios with correlated debt, account history, missed payments and income shocks. It also downloads and verifies the checksum of the UCI credit card archive. Pass `--card-archive /path/to/archive.zip` to train from a local copy.

The pipeline compares logistic regression and histogram gradient boosting on five folds of the training split (60%). It fits a sigmoid calibration on a separate 20% split and evaluates the selected model once on the 20% holdout. Both bundled models selected histogram gradient boosting.

| Dataset | Holdout rows | ROC AUC | Average precision | Brier score |
|---|---:|---:|---:|---:|
| Simulated Moroccan BNPL | 8,000 | 0.781 | 0.584 | 0.158 |
| UCI credit-card repayment | 6,000 | 0.763 | 0.537 | 0.137 |

The benchmark uses 30,000 credit-card customers observed from April through September 2005 and predicts default in the following month. The input features derive from payment status, credit limits, bills and payment amounts. This historical cohort measures benchmark performance in Taiwan. Moroccan BNPL performance requires local outcome data, time-based and segment validation, and locally evaluated decision thresholds. Source: Yeh, I. (2009), *Default of Credit Card Clients*, CC BY 4.0. [UCI Machine Learning Repository](https://doi.org/10.24432/C55S3H)

To train using your own labeled BNPL observations, pass `--bnpl-csv data/repayment_outcomes.csv`. The CSV needs `income_mad`, `order_amount_mad`, `bureau_risk_tier`, `debt_to_income`, `previous_orders`, `late_payments`, `num_open_accounts`, `account_age_days` and a binary `defaulted` outcome. Use values available at the time of scoring and label outcomes consistently over a defined performance window. The repository ignores the local `data/` directory.

## API

| Method | Endpoint | Response |
|---|---|---|
| GET | `/health` | Model readiness and versions |
| POST | `/predict` | BNPL demo score, decision, optional MAD limit and rule-based reason codes |
| POST | `/predict/batch` | The same BNPL results for up to 100 records, in input order |
| POST | `/predict/card-default` | Next-month default probability under the UCI benchmark |
| GET | `/docs` | Interactive API schema |

The BNPL score uses order burden, debt-to-income, bureau tier and account and repayment history. The request still accepts the existing demographic and profile fields for client compatibility. The demo policy returns `REJECTED` from 0.55, `REVIEW` from 0.40 up to 0.55, and `APPROVED` below 0.40. The suggested limit can be null when the calculated amount falls below 500 MAD. The rule-based reason codes describe observed input conditions.

For the benchmark, supply the credit limit, six repayment statuses in UCI format, six bill amounts and six payment amounts, with each history in reverse chronological order and amounts in NTD. Each request describes an existing card account with six months of observations.
