"""Synthetic demonstration datasets (clearly labelled as samples)."""
import numpy as np
import pandas as pd


def retail_sales(n_days: int = 730, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    regions = ["North", "South", "East", "West"]
    products = {"Laptop": 900, "Monitor": 220, "Headphones": 85, "Keyboard": 60, "Webcam": 70, "Tablet": 450}
    channels = ["Online", "Retail", "Partner"]
    rows = []
    for i, d in enumerate(dates):
        season = 1 + 0.25 * np.sin(2 * np.pi * (d.dayofyear - 300) / 365) + (0.35 if d.month == 12 else 0)
        growth = 1 + 0.0006 * i
        for _ in range(rng.poisson(14)):
            region = rng.choice(regions, p=[0.3, 0.2, 0.3, 0.2])
            product = rng.choice(list(products), p=[0.15, 0.2, 0.25, 0.15, 0.1, 0.15])
            channel = rng.choice(channels, p=[0.5, 0.35, 0.15])
            marketing = max(0, rng.normal(120, 40)) * season
            discount = rng.choice([0, 0, 0, 5, 10, 15, 20])
            price = products[product] * (1 - discount / 100) * rng.normal(1, 0.03)
            units = max(1, int(rng.poisson(2 + marketing / 120 + discount / 8) * season * growth))
            # South region declines in the final quarter of the data (a planted root cause to discover)
            if region == "South" and i > n_days - 90:
                units = max(1, int(units * 0.55))
            revenue = round(price * units, 2)
            rows.append((d, region, product, channel, round(marketing, 2), discount, round(price, 2), units, revenue,
                         round(rng.uniform(3.2, 5.0), 1)))
    df = pd.DataFrame(rows, columns=["order_date", "region", "product", "channel", "marketing_spend", "discount_pct",
                                     "unit_price", "units", "revenue", "customer_rating"])
    df.insert(0, "order_id", np.arange(100001, 100001 + len(df)))
    # realistic quality issues
    idx = rng.choice(len(df), 40, replace=False)
    df.loc[idx[:20], "customer_rating"] = np.nan
    df.loc[idx[20:30], "channel"] = df.loc[idx[20:30], "channel"].str.lower()
    df.loc[idx[30:], "region"] = df.loc[idx[30:], "region"] + " "
    df = pd.concat([df, df.sample(15, random_state=seed)], ignore_index=True)
    return df


def customer_churn(n: int = 4000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    monthly = np.round(rng.normal(70, 25, n).clip(18, 140), 2)
    support_calls = rng.poisson(1.5, n)
    internet = rng.choice(["Fiber", "DSL", "None"], n, p=[0.45, 0.4, 0.15])
    age = rng.integers(18, 85, n)
    gender = rng.choice(["Female", "Male"], n)
    payment = rng.choice(["Card", "Bank transfer", "Electronic check", "Mailed check"], n)
    logit = (-1.2 - 0.045 * tenure + 0.02 * (monthly - 70) + 0.35 * support_calls
             + np.where(contract == "Month-to-month", 1.3, np.where(contract == "One year", 0, -1.2))
             + np.where(internet == "Fiber", 0.4, 0) + np.where(payment == "Electronic check", 0.5, 0))
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    df = pd.DataFrame({"customer_id": [f"C{100000 + i}" for i in range(n)], "gender": gender, "age": age,
                       "tenure_months": tenure, "contract": contract, "internet_service": internet,
                       "payment_method": payment, "monthly_charges": monthly,
                       "total_charges": np.round(monthly * tenure * rng.normal(1, 0.05, n), 2),
                       "support_calls": support_calls, "churn": np.where(churn, "Yes", "No")})
    df.loc[rng.choice(n, 60, replace=False), "total_charges"] = np.nan
    return df


SAMPLES = {
    "retail_sales": ("Sample — Retail sales", "Synthetic daily retail orders (2 years) for demonstration.", retail_sales),
    "customer_churn": ("Sample — Customer churn", "Synthetic telecom customers with churn labels for demonstration.",
                       customer_churn),
}
