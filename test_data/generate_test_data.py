"""Generate a synthetic e-commerce orders dataset for testing the platform.

Run:  backend\\.venv\\Scripts\\python.exe test_data\\generate_test_data.py
Writes ecommerce_orders.csv and ecommerce_orders.xlsx next to this script.
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
N_CUSTOMERS = 1500
OUT = Path(__file__).resolve().parent

# ---- customers
segments = rng.choice(["Consumer", "Small Business", "Enterprise"], N_CUSTOMERS, p=[0.6, 0.3, 0.1])
customers = pd.DataFrame({
    "customer_id": [f"CU{10000 + i}" for i in range(N_CUSTOMERS)],
    "segment": segments,
    "region": rng.choice(["North", "South", "East", "West", "Central"], N_CUSTOMERS, p=[0.25, 0.2, 0.25, 0.2, 0.1]),
    "age": rng.integers(18, 75, N_CUSTOMERS),
    "loyalty_member": rng.choice(["Yes", "No"], N_CUSTOMERS, p=[0.35, 0.65]),
    "signup_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 700, N_CUSTOMERS), unit="D"),
})

products = {"Laptop": 950, "Smartphone": 700, "Monitor": 230, "Headphones": 90, "Keyboard": 55, "Printer": 180, "Tablet": 420}
channels = ["Website", "Mobile App", "Marketplace"]

rows = []
dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
for i, d in enumerate(dates):
    season = 1 + 0.2 * np.sin(2 * np.pi * (d.day_of_year - 80) / 365) + (0.4 if d.month in (11, 12) else 0)
    trend = 1 + 0.0005 * i
    for _ in range(rng.poisson(9 * season * trend)):
        c = customers.iloc[rng.integers(0, N_CUSTOMERS)]
        product = rng.choice(list(products), p=[0.12, 0.18, 0.15, 0.2, 0.15, 0.08, 0.12])
        discount = rng.choice([0, 0, 0, 5, 10, 15, 25])
        marketing = round(max(0, rng.normal(40, 15)) * season, 2)
        qty = max(1, int(rng.poisson(1.3 + marketing / 60 + discount / 20)))
        if c.segment == "Enterprise":
            qty *= int(rng.integers(2, 6))
        price = round(products[product] * (1 - discount / 100) * rng.normal(1, 0.04), 2)
        ch = rng.choice(channels, p=[0.5, 0.3, 0.2])
        # Planted root cause: Marketplace orders drop sharply from October 2025.
        if ch == "Marketplace" and d >= pd.Timestamp("2025-10-01") and rng.random() < 0.6:
            continue
        delivery = max(1, int(rng.normal(4 if ch != "Marketplace" else 6, 1.5)))
        rating = float(np.clip(round(rng.normal(4.4 - 0.25 * max(0, delivery - 4), 0.6), 1), 1, 5))
        # Planted relationship: slow delivery + low rating + no loyalty -> more returns
        logit = -3 + 0.35 * (delivery - 4) - 0.8 * (rating - 4) + (0.5 if c.loyalty_member == "No" else -0.3)
        returned = "Yes" if rng.random() < 1 / (1 + np.exp(-logit)) else "No"
        rows.append([d.strftime("%Y-%m-%d"), c.customer_id, c.segment, c.region, int(c.age), c.loyalty_member, ch, product,
                     qty, price, discount, marketing, round(qty * price, 2), delivery, rating, returned])

df = pd.DataFrame(rows, columns=["order_date", "customer_id", "segment", "region", "customer_age", "loyalty_member",
                                 "channel", "product", "quantity", "unit_price", "discount_pct", "marketing_spend",
                                 "revenue", "delivery_days", "rating", "returned"])
df.insert(0, "order_id", [f"ORD-{200000 + i}" for i in range(len(df))])

# ---- deliberate data-quality issues for the Cleaning Studio
n = len(df)
idx = rng.permutation(n)
df["rating"] = df["rating"].astype(object)
df.loc[idx[:300], "rating"] = np.nan                                      # missing values
df.loc[idx[300:450], "customer_age"] = np.nan                             # missing values
df.loc[idx[450:520], "region"] = df.loc[idx[450:520], "region"].str.upper()   # inconsistent case
df.loc[idx[520:580], "channel"] = df.loc[idx[520:580], "channel"] + "  "      # trailing whitespace
df.loc[idx[580:600], "product"] = "Labtop"                                # typo category
df.loc[idx[600:615], "quantity"] = -1                                     # invalid negative quantities
df.loc[idx[615:625], "revenue"] = df.loc[idx[615:625], "revenue"] * 40    # extreme outliers
df["unit_price"] = df["unit_price"].map(lambda v: f"${v:,.2f}")           # currency-formatted text
df.loc[idx[625:630], "unit_price"] = "N/A"                                # unparseable entries
df = pd.concat([df, df.sample(40, random_state=1)], ignore_index=True)    # duplicate rows
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv(OUT / "ecommerce_orders.csv", index=False)
df.head(5000).to_excel(OUT / "ecommerce_orders.xlsx", index=False)
print(f"Wrote {len(df):,} rows x {df.shape[1]} columns to {OUT}")
