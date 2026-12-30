"""Claim checker: a sentence survives only if the retrieved documents support it.

Tests, all of which must pass:
  1. no prohibited promise (guaranteed approval, risk-free, ...)
  2. every number in the sentence appears, with its unit, in ONE evidence chunk
  3. each rate or amount goes with the same thing as in the document
  4. scope is not overstated: "every", "unlimited", an introductory APR, prepaid hotels
  5. a natural language inference model says that chunk entails the sentence
"""
import re
from functools import lru_cache

from .config import NLI_MODEL

ENTAIL_THRESHOLD = 0.50  # chosen on the dev split of eval/claims.json, see eval/run_offline.py
BANNED = re.compile(
    r"guarante|pre-?approved|already (been )?approved|instant(ly)? approv|risk[- ]free|no credit check|everyone (is|gets)|"
    r"(will|to) be approved|best (card|rate)|(?<!not )(?<!no )unlimited spending|no risk|free money|act now|last chance", re.I)
CLAIM = re.compile(
    r"\d|\$|%|\b(fees?|points|miles|cash(?! flow)|credits|apr|interest|bonus|earns?|earning|lounges?|rewards|insurance|free|unlimited|"
    r"waived?|voucher|gift|discount|approv\w+|charge|complimentary)\b", re.I)
WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "ten": "10", "twelve": "12"}
NUM = re.compile(r"(\$)?(\d[\d,]*(?:\.\d+)?)\s?(k|m|million|thousand)?\b\s?(%|percent|x\b)?", re.I)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\bU\.S\.", "US", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def numbers(text: str) -> set[tuple]:
    text = re.sub(r"\bU\.S\.", "US", text)
    text = re.sub(r"\b(no|zero) annual fee", "$0 annual fee", text, flags=re.I)
    text = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: WORDS[m[1].lower()], text, flags=re.I)
    text = re.sub(r"(?<=\d)x\b", " x", text, flags=re.I)
    out = set()
    for cur, num, mult, unit in NUM.findall(text):
        v = float(num.replace(",", "")) * {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}.get(mult.lower(), 1)
        unit = "$" if cur else {"%": "%", "percent": "%", "x": "x"}.get(unit.lower(), "")
        out.add((v, unit))
    return out


def numbers_ok(claim: str, evidence: str) -> bool:
    have = numbers(evidence)
    return all((v, u) in have for v, u in numbers(claim))


RATE = re.compile(r"\$\d[\d,]*(?:\.\d+)?k?|\d+(?:\.\d+)?\s?(?:x\b|%)", re.I)
GENERIC = set("points point miles mile cash back card business earn earns earning eligible purchases purchase spend "
              "spending your you the a an on at in for of and or with to it its made each every year calendar up "
              "all other first when get gives give membership rewards bonus is are that this".split())


def _rate_contexts(text: str) -> list[tuple[str, set]]:
    """[(rate, content words between it and the next rate or sentence end)]"""
    out = []
    for sent in split_sentences(text):
        ms = list(RATE.finditer(sent))
        for m, nxt in zip(ms, ms[1:] + [None]):
            words = re.findall(r"[a-z]{3,}", sent[m.end(): nxt.start() if nxt else None].lower())
            out.append((m[0].replace(" ", "").lower(), {w.rstrip("s") for w in words if w not in GENERIC}))
    return out


def rates_ok(claim: str, evidence: str) -> bool:
    """Each rate or amount must go with the same things as in the document.

    '6X at restaurants' fails when the document says 6X at hotels and 4X at restaurants.
    '$300 on Squarespace' fails when the document says $300 on ChatGPT and $150 on Squarespace.
    """
    have = _rate_contexts(evidence)
    for rate, ctx in _rate_contexts(claim):
        mine = set().union(*(w for r, w in have if r == rate))
        others = set().union(*(w for r, w in have if r != rate))
        if ctx & (others - mine) or (ctx and "$" not in rate and not ctx & mine):
            return False
    return True


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9$%]+", " ", text.lower().replace("u.s.", "us")).strip()


def overstated(claim: str, evidence: str) -> bool:
    c, e = claim.lower(), evidence.lower()
    if re.search(r"\b(every|each|all|everything|always|any)\b", c) and not re.search(r"\b(every|each|all|any|a year)\b", e):
        return True
    if "unlimited" in c.replace("not unlimited", "") and "unlimited" not in e.replace("not unlimited", ""):
        return True
    if re.search(r"\b(hotels?|stays)\b", c) and "prepaid" in e and "prepaid" not in c:
        return True  # the condition that limits the hotel rate was dropped
    return bool(re.search(r"\b0(\.0)?%", c) and "introductory" in e and "intro" not in c)


@lru_cache(1)
def nli():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(NLI_MODEL, device="cpu")


_SCORES: dict[tuple[str, str], float] = {}


def entailment(pairs: list[tuple[str, str]]) -> list[float]:
    new = [p for p in dict.fromkeys(pairs) if p not in _SCORES]
    if new:  # output columns: contradiction, entailment, neutral
        _SCORES.update(zip(new, map(float, nli().predict(new, apply_softmax=True)[:, 1])))
    return [_SCORES[p] for p in pairs]


def is_claim(sentence: str, product: str = "") -> bool:
    """Naming the card is not a claim about it, so the product name is ignored."""
    return bool(CLAIM.search(re.sub(re.escape(product), "", sentence, flags=re.I) if product else sentence))


def check(sentence: str, evidence: list[dict], use_nli=True, threshold=None) -> dict:
    """Return {ok, reason, source, score}. `evidence` is the retrieved chunks for ONE product."""
    if BANNED.search(sentence):
        return dict(ok=False, reason="prohibited promise", source=None, score=0.0)
    for e in evidence:  # copied word for word: supported, no model needed
        if len(sentence.split()) > 4 and _norm(sentence) in _norm(e["text"]):
            return dict(ok=True, reason="verbatim", source=e["id"], score=1.0)
    cands = [e for e in evidence if numbers_ok(sentence, e["text"])]
    if not cands:
        return dict(ok=False, reason="number not in retrieved documents", source=None, score=0.0)
    cands = [e for e in cands if rates_ok(sentence, e["text"]) and not overstated(sentence, e["text"])]
    if not cands:
        return dict(ok=False, reason="rate or scope differs from retrieved documents", source=None, score=0.0)
    if not use_nli:
        return dict(ok=True, reason="rules passed", source=cands[0]["id"], score=1.0)
    s = entailment([(e["text"], sentence) for e in cands])
    i = max(range(len(s)), key=s.__getitem__)
    ok = s[i] >= (ENTAIL_THRESHOLD if threshold is None else threshold)
    return dict(ok=ok, reason="supported" if ok else "not entailed by retrieved documents",
                source=cands[i]["id"] if ok else None, score=round(s[i], 3))
