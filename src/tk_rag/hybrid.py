"""Hybrid retrieval: BM25 and embeddings, fused by rank.

BM25 finds the articles that share words with the question. Embeddings find the ones that say
the same thing in other words, which matters when people ask in everyday language and the Code
answers in legal terms. Each method ranks the articles on its own; Reciprocal Rank Fusion gives
every article the sum of 1 / (k + rank) over the two rankings, so an article that is high in
both comes first, and the two score scales never have to be compared.

Every paragraph is embedded separately, with its article heading in front, so a short list
item still says what it is about. An article ranks by its closest paragraph. The passages shown
for an article are its paragraphs fused the same way: by query terms and by closeness.

The vectors take about a minute to compute on a laptop CPU, once. They are kept in TK_RAG_CACHE
(default ~/.cache/tk-rag) under a name that changes with the model and the text, and searched
in memory, or in Qdrant when QDRANT_URL is set (see vector_store.py).

    python -m tk_rag.hybrid ["вопрос"]   downloads the model and computes the vectors ahead of time
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from .corpus import Corpus
from .retrieval import Hit, Retriever
from .vector_store import make_store

log = logging.getLogger(__name__)

RRF_K = 60  # the constant from the RRF paper (Cormack et al., 2009), not tuned here
FUSION_DEPTH = 200  # articles from each ranking that take part in the fusion
DENSE_CHUNKS = 1000  # closest paragraphs fetched to rank the articles by


def rrf(rankings: Iterable[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: each item scores the sum of 1 / (k + rank) over the rankings."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


def cache_dir() -> Path:
    return Path(os.environ.get("TK_RAG_CACHE") or Path.home() / ".cache" / "tk-rag")


class HybridRetriever(Retriever):
    """Retriever with the same interface; lexical=False leaves the embeddings alone (for the eval)."""

    method = "hybrid"

    def __init__(
        self,
        corpus: Corpus,
        embedder=None,
        qdrant_client=None,
        lexical: bool = True,
        rrf_k: int = RRF_K,
        depth: int = FUSION_DEPTH,
        **options,
    ) -> None:
        super().__init__(corpus, **options)
        if embedder is None:
            from .embeddings import Embedder

            embedder = Embedder()
        self.embedder = embedder
        self.lexical = lexical
        self.method = "hybrid" if lexical else "dense"
        self.rrf_k = rrf_k
        self.depth = depth

        texts: list[str] = []
        payloads: list[dict] = []
        owners: list[int] = []
        self.offsets: list[int] = []  # where each article's paragraphs start among the vectors
        for index, article in enumerate(self.articles):
            self.offsets.append(len(texts))
            for position, paragraph in enumerate(article.paragraphs):
                texts.append(f"{article.heading}\n{paragraph}")
                payloads.append({"article": article.number, "paragraph": position})
                owners.append(index)
        self.owners = np.array(owners)
        digest = hashlib.sha256(embedder.name.encode())
        for text in texts:
            digest.update(b"\0" + text.encode())
        self.fingerprint = digest.hexdigest()[:16]
        self.vectors = self._load_vectors(texts)
        self.store = make_store(self.vectors, payloads, self.fingerprint, qdrant_client)

    def _load_vectors(self, texts: list[str]) -> np.ndarray:
        path = cache_dir() / f"vectors-{self.fingerprint}.npy"
        if path.exists():
            vectors = np.load(path)
            if vectors.shape == (len(texts), self.embedder.dim):
                return vectors
        log.info("Embedding %d paragraphs with %s, once", len(texts), self.embedder.name)
        started = time.perf_counter()
        vectors = self.embedder.embed_passages(texts)
        log.info("Embedded in %.0f s", time.perf_counter() - started)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f"{path.stem}.partial.npy")
            np.save(partial, vectors)
            os.replace(partial, path)
        except OSError as exc:
            log.warning("Could not cache the vectors in %s: %s", path.parent, exc)
        return vectors

    def search(self, question: str, top_k: int = 5, passages: int = 2) -> list[Hit]:
        hits = self.reference_hits(question, passages)
        seen = {h.article.number for h in hits}
        query = self.query_terms(question)
        query_vector = self.embedder.embed_query(question)
        rankings = [self.dense_ranking(query_vector)]
        if self.lexical:
            rankings.insert(0, [index for index, _ in self.bm25.top(query, self.depth)])
        for index, score in rrf(rankings, self.rrf_k):
            if len(hits) >= top_k:
                break
            article = self.articles[index]
            if article.number in seen:
                continue
            seen.add(article.number)
            found = self.fused_passages(index, query, query_vector, passages)
            hits.append(Hit(article, round(score, 4), found, self.method))
        return hits[:top_k]

    def dense_ranking(self, query_vector: np.ndarray) -> list[int]:
        """Articles in the order of their closest paragraph."""
        ranking: list[int] = []
        seen: set[int] = set()
        for chunk, _ in self.store.search(query_vector, DENSE_CHUNKS):
            index = int(self.owners[chunk])
            if index not in seen:
                seen.add(index)
                ranking.append(index)
                if len(ranking) == self.depth:
                    break
        return ranking

    def fused_passages(
        self, index: int, query: Counter[str], query_vector: np.ndarray, limit: int
    ) -> list[str]:
        """The article's best paragraphs by terms and by closeness, in the order of the text."""
        article = self.articles[index]
        paragraphs = article.paragraphs
        start = self.offsets[index]
        closeness = self.vectors[start : start + len(paragraphs)] @ query_vector
        rankings = [[int(i) for i in np.argsort(-closeness, kind="stable")]]
        if self.lexical:
            scores = self.paragraph_scores(article, query)
            rankings.insert(0, sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i]))
        best = sorted(position for position, _ in rrf(rankings, self.rrf_k)[:limit])
        return [paragraphs[position] for position in best]


def main() -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="python -m tk_rag.hybrid",
        description="Download the model and compute the vectors, so the server starts without waiting.",
    )
    parser.add_argument("question", nargs="?", help="also run one search")
    args = parser.parse_args()
    logging.basicConfig(format="%(message)s")
    logging.getLogger("tk_rag").setLevel(logging.INFO)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    started = time.perf_counter()
    retriever = HybridRetriever(Corpus.load())
    print(
        f"{len(retriever.owners)} paragraphs of {len(retriever.articles)} articles, "
        f"{retriever.embedder.name}, store: {retriever.store.name}, "
        f"ready in {time.perf_counter() - started:.1f} s"
    )
    if args.question:
        for hit in retriever.search(args.question):
            print(f"  {hit.score:>7}  {hit.article.heading}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
