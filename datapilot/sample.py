"""Synthetic telecom churn data with realistic problems to clean up."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_sample(rows: int = 1500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], rows, p=[0.55, 0.25, 0.2])
    tenure = rng.integers(1, 72, rows)
    internet = rng.choice(["Fiber", "DSL", "No internet"], rows, p=[0.45, 0.38, 0.17])
    charges = (np.select([internet == "Fiber", internet == "DSL"], [80, 55], 22)
               + rng.normal(0, 9, rows)).round(2)
    tickets = rng.poisson(1.2, rows)
    logit = (-1.3 + 1.4 * (contract == "Month-to-month") - 1.0 * (contract == "Two year")
             - 0.035 * tenure + 0.022 * (charges - 55) + 0.42 * tickets)
    churn = np.where(rng.random(rows) < 1 / (1 + np.exp(-logit)), "Yes", "No")

    df = pd.DataFrame({
        "customer_id": [f"C{100000 + i}" for i in range(rows)],
        "signup_date": (pd.Timestamp("2026-11-30") - pd.to_timedelta(tenure * 30, unit="D")).strftime("%Y-%m-%d"),
        "region": rng.choice(["Cairo", "Alexandria", "Giza", "Delta", "Upper Egypt"], rows),
        "contract": contract,
        "internet_service": internet,
        "tenure_months": tenure,
        "monthly_charges": charges,
        "total_charges": (charges * tenure * rng.uniform(0.95, 1.05, rows)).round(2),
        "support_tickets": tickets,
        "churn": churn,
    })
    # Deliberate quality problems: gaps, stray spaces, outliers and duplicated rows.
    df.loc[rng.choice(rows, rows // 20, replace=False), "monthly_charges"] = np.nan
    df.loc[rng.choice(rows, rows // 30, replace=False), "internet_service"] = None
    df.loc[rng.choice(rows, 15, replace=False), "region"] = " Cairo "
    df.loc[rng.choice(rows, 8, replace=False), "total_charges"] *= 6
    return pd.concat([df, df.sample(25, random_state=seed)], ignore_index=True)
