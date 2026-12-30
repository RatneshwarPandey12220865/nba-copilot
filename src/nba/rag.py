"""Three retrievers over the product knowledge base: TF-IDF (baseline), dense, hybrid."""
import json
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import EMBED_MODEL, KNOWLEDGE

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_chunks(path=KNOWLEDGE) -> list[dict]:
    chunks = json.loads(path.read_text(encoding="utf8"))
    bad = [c["id"] for c in chunks if not c["source_url"].startswith("https://www.americanexpress.com/")]
    if bad:  # source allowlist: a planted document cannot enter the index
        raise ValueError(f"untrusted source for {bad}")
    return chunks


@lru_cache(1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


class Retriever:
    def __init__(self, chunks=None, dense=True):
        self.chunks = chunks or load_chunks()
        self.by_id = {c["id"]: c for c in self.chunks}
        texts = [f"{c['product']}. {c['title']}. {c['text']}" for c in self.chunks]
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.sparse = self.tfidf.fit_transform(texts)
        self.vecs = embedder().encode(texts, normalize_embeddings=True) if dense else None

    def search(self, query: str, k=3, mode="dense", product_id=None) -> list[dict]:
        sims = []
        if mode in ("tfidf", "hybrid"):
            sims.append((self.sparse @ self.tfidf.transform([query]).T).toarray().ravel())
        if mode in ("dense", "hybrid"):
            sims.append(self.vecs @ embedder().encode(QUERY_PREFIX + query, normalize_embeddings=True))
        # Reciprocal rank fusion; with one retriever this is just its own ranking.
        score = np.zeros(len(self.chunks))
        for s in sims:
            score[np.argsort(-s, kind="stable")] += 1 / (60 + np.arange(len(s)))
        order = [i for i in np.argsort(-score, kind="stable")
                 if product_id is None or self.chunks[i]["product_id"] == product_id]
        return [self.chunks[i] for i in order[:k]]
