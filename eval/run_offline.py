"""Evaluation that needs no LLM: retrieval, claim checker, recommendation sensitivity."""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from nba import checker
from nba.config import PROCESSED, REPORTS
from nba.data import synthetic_profile
from nba.rag import Retriever, load_chunks
from nba.recommend import rank_cards

HERE = Path(__file__).parent


def retrieval(rag):
    qs, out = json.loads((HERE / "retrieval.json").read_text()), {}
    for mode in ("tfidf", "dense", "hybrid"):
        ranks, t = [], time.perf_counter()
        for q in qs:
            ids = [c["id"] for c in rag.search(q["query"], k=10, mode=mode)]
            ranks.append(next((i + 1 for i, x in enumerate(ids) if x in q["relevant"]), None))
        ms = (time.perf_counter() - t) / len(qs) * 1000
        out[mode] = dict(hit_at_1=np.mean([r == 1 for r in ranks]), hit_at_3=np.mean([bool(r and r <= 3) for r in ranks]),
                         mrr_at_10=np.mean([1 / r if r else 0 for r in ranks]), ms_per_query=ms,
                         missed_top3=[q["query"] for q, r in zip(qs, ranks) if not r or r > 3])
        out[mode] = {k: round(float(v), 3) if not isinstance(v, list) else v for k, v in out[mode].items()}
    return dict(queries=len(qs), **out)


def claims():
    rows, chunks = json.loads((HERE / "claims.json").read_text()), load_chunks()
    ev = lambda p: [c for c in chunks if c["product_id"] == p]
    checker.entailment([(c["text"], r["claim"]) for r in rows for c in ev(r["product_id"])])  # one fast batch
    # Score once, then try thresholds on dev only.
    for r in rows:
        r["full"] = checker.check(r["claim"], ev(r["product_id"]), threshold=0)
        r["nums"] = checker.check(r["claim"], ev(r["product_id"]), use_nli=False)["ok"]
        r["nli"] = max(checker.entailment([(c["text"], r["claim"]) for c in ev(r["product_id"])]))

    def metric(rs, f):
        bad, good = [r for r in rs if not r["supported"]], [r for r in rs if r["supported"]]
        return dict(false_claims_blocked=f"{sum(not f(r) for r in bad)}/{len(bad)}",
                    true_claims_kept=f"{sum(f(r) for r in good)}/{len(good)}",
                    balanced_accuracy=round((np.mean([not f(r) for r in bad]) + np.mean([f(r) for r in good])) / 2, 3))
    dev, dev2, test = [[r for r in rows if r["split"] == s] for s in ("dev", "dev2", "test")]
    full = lambda t: lambda r: r["full"]["ok"] and r["full"]["score"] >= t
    grid = {t: metric(dev, full(t))["balanced_accuracy"] for t in (.1, .3, .5, .7, .8, .9, .95)}
    t = checker.ENTAIL_THRESHOLD
    return dict(dev=len(dev), dev2=len(dev2), test=len(test), dev2_full_checker=metric(dev2, full(t)), dev_threshold_grid=grid, threshold_used=t, on_test=dict(
        no_checker=metric(test, lambda r: True), rules_only=metric(test, lambda r: r["nums"]),
        nli_only=metric(test, lambda r: r["nli"] >= t), full_checker=metric(test, full(t))),
        test_errors=[dict(claim=r["claim"], supported=r["supported"], kind=r["kind"], score=r["full"]["score"])
                     for r in test if full(t)(r) != r["supported"]])


def sensitivity():
    c = pd.read_parquet(PROCESSED / "customers.parquet")
    ps = [synthetic_profile(i, s) for i, s in zip(c.customer_id, c.spend_180)]
    base = [rank_cards(p)[0]["product_id"] for p in ps]
    out = {"card_mix": dict(Counter(base).most_common())}
    for s in (0.5, 0.75, 1.25, 1.5):
        out[f"same_pick_if_points_worth_x{s}"] = round(float(np.mean([rank_cards(p, s)[0]["product_id"] == b for p, b in zip(ps, base)])), 3)
    return out


if __name__ == "__main__":
    rep = dict(retrieval=retrieval(Retriever()), claim_checker=claims(), recommendation=sensitivity())
    (REPORTS / "offline_eval.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
