import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)
N = 10_000

CITIES = [
    "Casablanca", "Rabat", "Marrakech", "Fes", "Tanger",
    "Agadir", "Meknes", "Oujda", "Kenitra", "Tetouan",
    "Safi", "El Jadida", "Nador", "Beni Mellal", "Autre",
]
CITY_PROBS = [
    0.22, 0.12, 0.10, 0.08, 0.08,
    0.06, 0.05, 0.04, 0.04, 0.03,
    0.03, 0.03, 0.03, 0.03, 0.06,
]

EMPLOYMENT_CATEGORIES = [
    "fonctionnaire",
    "salarie_prive",
    "auto_entrepreneur",
    "informel",
    "sans_emploi",
    "etudiant",
]
EMPLOYMENT_PROBS = [0.15, 0.28, 0.12, 0.25, 0.12, 0.08]


def generate_dataset(n: int = N) -> pd.DataFrame:
    age = np.random.randint(18, 70, n)
    income_mad = np.random.lognormal(mean=8.5, sigma=0.55, size=n).clip(1500, 60_000).round(2)
    employment_status = np.random.choice(EMPLOYMENT_CATEGORIES, n, p=EMPLOYMENT_PROBS)

    for i in range(n):
        if employment_status[i] == "fonctionnaire":
            income_mad[i] = np.clip(income_mad[i] * 1.3, 4500, 25000)
        elif employment_status[i] == "informel":
            income_mad[i] = np.clip(income_mad[i] * 0.55, 1500, 8000)
        elif employment_status[i] == "sans_emploi":
            income_mad[i] = np.clip(income_mad[i] * 0.15, 0, 3000)
        elif employment_status[i] == "etudiant":
            income_mad[i] = np.clip(income_mad[i] * 0.20, 0, 4000)

    income_mad = np.round(income_mad, 2)
    city = np.random.choice(CITIES, n, p=CITY_PROBS)

    city_boost = np.where(np.isin(city, ["Casablanca", "Rabat"]), 1.15,
                 np.where(np.isin(city, ["Tanger", "Marrakech"]), 1.05, 1.0))
    income_mad = np.round(income_mad * city_boost, 2)

    order_amount = np.random.exponential(2000, n).clip(100, 50_000).round(2)
    previous_orders = np.random.poisson(4, n)
    late_payments = np.random.poisson(1, n)
    late_payments = np.minimum(late_payments, previous_orders)
    account_age_days = np.random.randint(1, 1825, n)

    bureau_risk_tier = np.random.choice([1, 2, 3, 4, 5], n, p=[0.15, 0.30, 0.30, 0.15, 0.10])
    
    for i in range(n):
        if employment_status[i] == "fonctionnaire":
            bureau_risk_tier[i] = max(1, bureau_risk_tier[i] - 1)
        elif employment_status[i] in ("informel", "sans_emploi"):
            bureau_risk_tier[i] = min(5, bureau_risk_tier[i] + 1)

    debt_to_income = np.random.uniform(0.0, 0.8, n).round(3)
    num_open_accounts = np.random.randint(0, 8, n)

    has_cnss = np.where(
        np.isin(employment_status, ["fonctionnaire", "salarie_prive"]),
        np.random.choice([1, 0], n, p=[0.92, 0.08]),
        np.random.choice([1, 0], n, p=[0.10, 0.90])
    )

    phone_verified = np.random.choice([1, 0], n, p=[0.80, 0.20])

    tier_norm = (bureau_risk_tier - 1) / 4
    income_norm = (income_mad - 1500) / 58500
    dti_norm = debt_to_income
    late_rate = late_payments / (previous_orders + 1)
    order_income_ratio = order_amount / (income_mad + 1)

    risk_score = (
        + 1.8 * tier_norm
        + 1.2 * dti_norm
        + 0.9 * late_rate
        - 0.4 * income_norm
        + 0.4 * order_income_ratio
        + np.where(employment_status == "sans_emploi", 1.0, 0)
        + np.where(employment_status == "informel", 0.5, 0)
        + np.where(employment_status == "etudiant", 0.4, 0)
        - 0.3 * has_cnss
        - 0.2 * phone_verified
        + np.random.normal(0, 0.25, n)
        - 2.8
    )

    risk_prob = 1 / (1 + np.exp(-risk_score * 1.8))
    defaulted = (np.random.uniform(0, 1, n) < risk_prob).astype(int)

    return pd.DataFrame({
        "age": age,
        "income_mad": income_mad,
        "order_amount_mad": order_amount,
        "previous_orders": previous_orders,
        "late_payments": late_payments,
        "account_age_days": account_age_days,
        "bureau_risk_tier": bureau_risk_tier,
        "debt_to_income": debt_to_income,
        "employment_status": employment_status,
        "city": city,
        "num_open_accounts": num_open_accounts,
        "has_cnss": has_cnss,
        "phone_verified": phone_verified,
        "defaulted": defaulted,
    })


if __name__ == "__main__":
    output_path = Path("data/credit_data.csv")
    output_path.parent.mkdir(exist_ok=True)
    df = generate_dataset()
    df.to_csv(output_path, index=False)
    print(f"Dataset generated: {output_path} | Shape: {df.shape} | Default rate: {df['defaulted'].mean():.2%}")
