"""Transparent card choice: estimated yearly value = rewards + usable credits - annual fee."""
from .config import CARDS, CREDIT_USE, MIN_PROPENSITY, POINT_VALUE

NAMES = {"business_platinum": "Business Platinum Card", "business_gold": "Business Gold Card",
         "graphite_cash": "Graphite Business Cash Unlimited Card", "blue_business_cash": "Blue Business Cash Card",
         "blue_business_plus": "Blue Business Plus Credit Card", "business_green": "Business Green Rewards Card",
         "delta_gold": "Delta SkyMiles Gold Business Card", "delta_reserve": "Delta SkyMiles Reserve Business Card",
         "marriott_bonvoy": "Marriott Bonvoy Business Card", "hilton_honors": "Hilton Honors Business Card",
         "line_of_credit": "Business Line of Credit"}


def card_value(card_id: str, annual_spend: float, mix: dict, brand: str, point_value: dict) -> dict | None:
    c = CARDS[card_id]
    if c.get("needs") and c["needs"] != brand:
        return None
    spend = {k: annual_spend * v for k, v in mix.items()}
    if brand == "none" or c.get("needs") != brand:  # brand travel only earns extra on its own card
        spend["other_travel"] = spend.pop("brand_travel", 0)
    spend["other"] = annual_spend - sum(spend.values())
    earn = {k: v * c["rates"].get(k, c["base"]) for k, v in spend.items()}
    if "cap" in c:
        cap, after = c["cap"]
        capped = {"all": list(spend), "base": [k for k in spend if k not in c["rates"]]}.get(c["cap_on"], c["cap_on"])
        for rate in {c["rates"].get(k, c["base"]) for k in capped}:
            ks = [k for k in capped if c["rates"].get(k, c["base"]) == rate]
            s = sum(spend[k] for k in ks)
            for k in ks:
                earn[k] = spend[k] * (rate if s <= cap else (cap * rate + (s - cap) * after) / s)
    pv = point_value[c["cur"]]
    rewards = sum(earn.values()) * pv
    travel = spend.get("portal_travel", 0) + spend.get("brand_travel", 0)
    credits = CREDIT_USE * (min(c.get("travel_credits", 0), travel) + min(c.get("office_credits", 0), spend["office"] + spend["shipping"])
                            + min(c.get("brand_credits", 0), spend.get("brand_travel", 0)))
    top = max(earn, key=earn.get)
    return dict(product_id=card_id, product=NAMES[card_id], rewards=round(rewards), credits=round(credits),
                fee=c["fee"], net_value=round(rewards + credits - c["fee"]), top_category=top)


def rank_cards(profile: dict, scale=1.0) -> list[dict]:
    """`scale` multiplies every point value; used by the sensitivity test."""
    point_value = {k: v * (1 if k == "cash" else scale) for k, v in POINT_VALUE[profile["reward_preference"]].items()}
    vals = [card_value(c, profile["annual_spend_usd"], profile["spend_mix"], profile["travel_brand"], point_value) for c in CARDS]
    return sorted([v for v in vals if v], key=lambda v: (-v["net_value"], v["fee"]))


def next_best_action(profile: dict, propensity: float, spend_cv: float) -> dict:
    ranked = rank_cards(profile)
    best = ranked[0]
    return dict(action="pitch" if propensity >= MIN_PROPENSITY else "nurture", **best,
                runner_up=ranked[1]["product"], margin=best["net_value"] - ranked[1]["net_value"],
                propensity=round(propensity, 3), priority=round(propensity * max(best["net_value"], 0)),
                secondary="line_of_credit" if spend_cv > 1.5 else None)
