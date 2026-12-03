from pathlib import Path

import numpy as np
import pandas as pd

CITIES = (
    "Casablanca", "Rabat", "Marrakech", "Fes", "Tanger", "Agadir", "Meknes",
    "Oujda", "Kenitra", "Tetouan", "Safi", "El Jadida", "Nador", "Beni Mellal", "Autre",
)
EMPLOYMENT = (
    "fonctionnaire", "salarie_prive", "auto_entrepreneur", "informel", "sans_emploi", "etudiant",
)


def generate_dataset(n: int = 40_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.triangular(18, 32, 72, n).astype(int)
    employment = rng.choice(len(EMPLOYMENT), n, p=[0.15, 0.28, 0.12, 0.25, 0.12, 0.08])
    city = rng.choice(CITIES, n, p=[
        0.22, 0.12, 0.10, 0.08, 0.08, 0.06, 0.05, 0.04, 0.04, 0.03,
        0.03, 0.03, 0.03, 0.03, 0.06,
    ])
    income_centers = np.array([7800, 6400, 6100, 3300, 1200, 900])
    income = (income_centers[employment] * rng.lognormal(0, 0.53, n)).clip(0, 65_000)
    income[(employment >= 4) & (rng.random(n) < 0.20)] = 0
    account_age = rng.lognormal(5.7, 1.25, n).clip(1, 4500).astype(int)
    tenure_years = account_age / 365
    previous_orders = rng.poisson(np.minimum(18, tenure_years * rng.lognormal(0.5, 0.65, n)))

    # Financial stress affects both historical behavior and later outcomes.
    stress = rng.normal(0, 1, n)
    late_probability = 1 / (1 + np.exp(2.1 - 0.95 * stress))
    late_payments = rng.binomial(previous_orders, late_probability)
    open_accounts = rng.poisson(np.clip(0.3 + 0.045 * (age - 18) + income / 6800, 0, 8))
    debt = (rng.beta(1.5, 4.8, n) + 0.04 * open_accounts + 0.10 * stress).clip(0, 1)
    debt[open_accounts == 0] *= 0.35
    recent_late_rate = (late_payments + 1) / (previous_orders + 6)
    bureau_signal = 0.7 * stress + 1.2 * recent_late_rate + debt + rng.normal(0, 0.85, n)
    bureau_tier = np.digitize(bureau_signal, [-0.65, 0.12, 0.8, 1.55]) + 1

    order = (rng.lognormal(6.25, 0.85, n) * (1 + np.sqrt(income / 6000))).clip(100, 35_000)
    order_burden = order / np.maximum(income, 500)
    income_shock = rng.random(n) < (0.08 + 0.17 * (employment >= 2))
    log_odds = (
        -3.75 + 0.36 * bureau_tier + 0.85 * stress + 1.75 * debt
        + 1.3 * recent_late_rate + 0.8 * np.log1p(order_burden)
        + 1.05 * debt * (order_burden > 0.5) + 1.15 * income_shock
        + rng.normal(0, 0.45, n)
    )
    defaulted = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))

    return pd.DataFrame({
        "age": age,
        "income_mad": income.round(2),
        "employment_status": np.asarray(EMPLOYMENT)[employment],
        "city": city,
        "order_amount_mad": order.round(2),
        "bureau_risk_tier": bureau_tier,
        "debt_to_income": debt.round(4),
        "previous_orders": previous_orders,
        "late_payments": late_payments,
        "num_open_accounts": open_accounts,
        "account_age_days": account_age,
        "has_cnss": rng.binomial(1, np.where(employment < 2, 0.90, 0.14)),
        "phone_verified": rng.binomial(1, 0.87, n),
        "defaulted": defaulted,
    })


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "data" / "credit_data.csv"
    output.parent.mkdir(exist_ok=True)
    dataset = generate_dataset()
    dataset.to_csv(output, index=False)
    print(f"Generated {len(dataset):,} simulated observations at {output}")
