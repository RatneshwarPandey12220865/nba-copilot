"""Clean the real transactions, build time-safe features, attach SYNTHETIC profiles."""
import hashlib

import numpy as np
import pandas as pd

from .config import GBP_TO_USD, RAW

HORIZON = 90
FEATURES = ["recency", "orders_180", "spend_180", "spend_90", "avg_order", "tenure", "n_products",
            "return_rate", "active_months", "spend_cv", "trend", "is_uk"]
SECTORS = {  # synthetic spend mix by sector; the rest of the spend is "other"
    "Gift retail": dict(advertising=.12, shipping=.12, office=.03, restaurants=.02, portal_travel=.02, brand_travel=.01),
    "Homeware wholesale": dict(advertising=.05, shipping=.20, office=.04, restaurants=.02, portal_travel=.03, brand_travel=.02),
    "Events and hospitality": dict(advertising=.10, shipping=.03, office=.02, restaurants=.18, portal_travel=.12, brand_travel=.08),
    "E-commerce": dict(advertising=.28, shipping=.16, office=.02, restaurants=.02, portal_travel=.02, brand_travel=.01),
    "Import and export": dict(advertising=.02, shipping=.18, office=.03, restaurants=.04, portal_travel=.16, brand_travel=.12),
}
NOTES = ["Asked about managing cash flow before the holiday season.", "Prefers short emails.",
         "Opening a second location next year.", "Wants simple rewards with little admin.",
         "Owner travels to trade fairs each spring.", "Interested in separate cards for employees."]
FIRST = "Alex Sam Jordan Taylor Morgan Riley Casey Jamie Robin Avery".split()
LAST = "Carter Brooks Hayes Patel Nguyen Garcia Kim Walsh Osei Lindqvist".split()
ADJ = "Harbor Maple Northside Copper Juniper Lakeshore Sterling Willow Granite Orchard".split()


def load_transactions(path=RAW) -> pd.DataFrame:
    df = pd.read_parquet(path).rename(columns={"Customer_ID": "customer_id"})
    df = df.drop_duplicates()
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce")
    df = df.dropna(subset=["customer_id"])
    df["customer_id"] = df["customer_id"].astype(int)
    df["qty"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["date"] = pd.to_datetime(df["InvoiceDate"])
    df = df[df["price"] > 0]
    df["amount"] = df["qty"] * df["price"]
    df["cancelled"] = df["Invoice"].astype(str).str.startswith("C")
    return df[["customer_id", "Invoice", "StockCode", "Country", "date", "qty", "amount", "cancelled"]]


def features_at(tx: pd.DataFrame, cutoff: str, label: bool = True) -> pd.DataFrame:
    """Features from the 180 days before `cutoff`; labels from the 90 days starting at it."""
    t = pd.Timestamp(cutoff)
    past = tx[tx["date"] < t]
    window = past[past["date"] >= t - pd.Timedelta(days=180)]
    buys = window[~window["cancelled"]]
    g = buys.groupby("customer_id")
    f = pd.DataFrame({
        "recency": (t - g["date"].max()).dt.days,
        "orders_180": g["Invoice"].nunique(),
        "spend_180": g["amount"].sum(),
        "n_products": g["StockCode"].nunique(),
        "is_uk": (g["Country"].first() == "United Kingdom").astype(int),
    })
    recent = buys[buys["date"] >= t - pd.Timedelta(days=90)]
    f["spend_90"] = recent.groupby("customer_id")["amount"].sum().reindex(f.index).fillna(0)
    f["avg_order"] = f["spend_180"] / f["orders_180"]
    f["tenure"] = (t - past.groupby("customer_id")["date"].min().reindex(f.index)).dt.days
    returned = -window[window["cancelled"]].groupby("customer_id")["amount"].sum()
    f["return_rate"] = (returned.reindex(f.index).fillna(0) / f["spend_180"]).clip(0, 1)
    month = ((t - buys["date"]).dt.days // 30).clip(upper=5)
    monthly = buys.pivot_table(index="customer_id", columns=month, values="amount", aggfunc="sum", fill_value=0)
    f["active_months"] = (monthly > 0).sum(axis=1)
    f["spend_cv"] = monthly.std(axis=1) / monthly.mean(axis=1)
    f["trend"] = f["spend_90"] / f["spend_180"]
    if label:
        fut = tx[(tx["date"] >= t) & (tx["date"] < t + pd.Timedelta(days=HORIZON)) & ~tx["cancelled"]]
        f["y_spend"] = fut.groupby("customer_id")["amount"].sum().reindex(f.index).fillna(0)
        f["y_active"] = (f["y_spend"] > 0).astype(int)
    f["cutoff"] = cutoff
    return f.reset_index()


def synthetic_profile(customer_id: int, spend_180_gbp: float) -> dict:
    """Deterministic, clearly labelled fake company profile for a real anonymous customer id."""
    seed = int(hashlib.sha256(str(customer_id).encode()).hexdigest()[:8], 16)
    r = np.random.default_rng(seed)
    sector = r.choice(list(SECTORS))
    first, last, adj = r.choice(FIRST), r.choice(LAST), r.choice(ADJ)
    share = r.uniform(0.02, 0.10)  # share of the firm's total spend seen at this one supplier
    annual = float(np.clip(spend_180_gbp * 2 * GBP_TO_USD / share, 5_000, 2_000_000))
    company = f"{adj} {sector.split()[0]} Co."
    return dict(
        synthetic=True, customer_id=int(customer_id), company=company, sector=str(sector),
        contact_name=f"{first} {last}", email=f"{first}.{last}@{adj}-{customer_id}.example.com".lower(),
        phone=f"555-01{r.integers(10, 99)}", annual_spend_usd=round(annual, -2),
        spend_mix=SECTORS[str(sector)],
        travel_brand=str(r.choice(["none", "Delta", "Marriott", "Hilton"], p=[.55, .19, .13, .13])),
        crm_note=str(r.choice(NOTES)), reward_preference=str(r.choice(["cash", "points"])))
