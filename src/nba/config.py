"""Paths, model settings and every business assumption, in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/online_retail_ii.parquet"
KNOWLEDGE = ROOT / "data/knowledge/products.json"
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

# Any OpenAI-compatible endpoint works. The default is a free local model in Ollama.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"

GBP_TO_USD = 1.30  # assumption, only used to size synthetic total spend
MIN_PROPENSITY = 0.35  # below this the action is "nurture", not a card pitch

# ASSUMPTION: dollar value of one point or mile. Not published by Amex. A business that
# prefers points is assumed to redeem them for travel, where they are worth more.
POINT_VALUE = {
    "cash": {"mr": 0.010, "sky": 0.010, "bonvoy": 0.006, "hilton": 0.004, "cash": 0.01},
    "points": {"mr": 0.015, "sky": 0.012, "bonvoy": 0.008, "hilton": 0.005, "cash": 0.01},
}

# Earn rates per dollar by spend category; numbers come from data/knowledge.
# `cap` = (annual spend cap for the capped rates, rate after the cap).
CARDS = {
    "business_platinum": dict(cur="mr", fee=895, rates=dict(portal_travel=5), base=1,
                              travel_credits=800),  # $600 hotel + $200 airline fee credits
    # ASSUMPTION: advertising and restaurants count as 4X categories. The public page
    # we could read does not list the categories, so check the terms before real use.
    "business_gold": dict(cur="mr", fee=375, rates=dict(portal_travel=3, advertising=4, restaurants=4),
                          base=1, cap=(150_000, 1), cap_on=("advertising", "restaurants"),
                          office_credits=240),
    "graphite_cash": dict(cur="cash", fee=295, rates=dict(portal_travel=5), base=2),
    "blue_business_cash": dict(cur="cash", fee=0, rates={}, base=2, cap=(50_000, 1), cap_on="all"),
    "blue_business_plus": dict(cur="mr", fee=0, rates={}, base=2, cap=(50_000, 1), cap_on="all"),
    "business_green": dict(cur="mr", fee=95, rates=dict(portal_travel=2), base=1),
    "delta_gold": dict(cur="sky", fee=150, base=1, needs="Delta",
                       rates=dict(brand_travel=2, restaurants=2, shipping=2, advertising=2)),
    "delta_reserve": dict(cur="sky", fee=650, base=1, needs="Delta",
                          rates=dict(brand_travel=3, shipping=1.5, office=1.5)),
    "marriott_bonvoy": dict(cur="bonvoy", fee=125, base=2, needs="Marriott",
                            rates=dict(brand_travel=6, restaurants=4, shipping=4)),
    "hilton_honors": dict(cur="hilton", fee=195, base=5, needs="Hilton",
                          rates=dict(brand_travel=12), cap=(100_000, 3), cap_on="base",
                          brand_credits=240),
}
CREDIT_USE = 0.5  # ASSUMPTION: a business uses half of the credits that fit it
