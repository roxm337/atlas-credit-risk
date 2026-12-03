import numpy as np
import pandas as pd

BNPL_FIELDS = (
    "income_mad", "order_amount_mad", "bureau_risk_tier", "debt_to_income",
    "previous_orders", "late_payments", "num_open_accounts", "account_age_days",
)
BNPL_FEATURES = (
    "order_to_income", "bureau_risk_tier", "debt_to_income", "previous_orders",
    "late_payments", "late_payment_rate", "num_open_accounts", "account_age_days",
)
CARD_FEATURES = (
    "latest_delay", "max_delay", "delayed_months", "mean_delay",
    "latest_utilization", "mean_utilization", "max_utilization",
    "latest_payment_to_limit", "mean_payment_to_limit",
)


def bnpl_features(raw: pd.DataFrame) -> pd.DataFrame:
    features = raw.loc[:, list(BNPL_FIELDS)].astype(float)
    features["order_to_income"] = np.log1p(
        features.pop("order_amount_mad") / features.pop("income_mad").clip(lower=1)
    )
    features["late_payment_rate"] = features["late_payments"] / features["previous_orders"].clip(lower=1)
    return features.loc[:, list(BNPL_FEATURES)]


def card_features(accounts: list[dict]) -> pd.DataFrame:
    limits = np.asarray([account["credit_limit"] for account in accounts])[:, None]
    delays = np.maximum(0, [account["repayment_status"] for account in accounts])
    balances = np.asarray([account["bill_amounts"] for account in accounts])
    payments = np.asarray([account["payment_amounts"] for account in accounts])
    utilization = np.log1p(balances.clip(min=0) / limits)
    payment_to_limit = np.log1p(payments / limits)
    columns = np.column_stack((
        delays[:, 0], delays.max(axis=1), (delays > 0).sum(axis=1), delays.mean(axis=1),
        utilization[:, 0], utilization.mean(axis=1), utilization.max(axis=1),
        payment_to_limit[:, 0], payment_to_limit.mean(axis=1),
    ))
    return pd.DataFrame(columns, columns=CARD_FEATURES)
