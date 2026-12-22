"""Hybrid retrieval with a stand-in embedder: the fusion, the cache and the two vector stores.

The real model is tested only when TK_RAG_TEST_MODEL=1 (it downloads 470 MB); CI does that in
the vector job. Without the vector extra (numpy) the whole module is skipped.
"""

import os
import zlib

import pytest

np = pytest.importorskip("numpy")

from tk_rag.hybrid import HybridRetriever, rrf  # noqa: E402
from tk_rag.text import tokenize  # noqa: E402

QUESTIONS = [
    "Сколько длится испытательный срок?",
    "Могут ли заставить работать ночью?",
    "Как оплачиваются сверхурочные?",
]


class HashEmbedder:
    """Each word stem gets a fixed random vector; a text is their normalized sum. No model."""

    name = "test-hash-embedder"
    dim = 64

    def __init__(self) -> None:
        self.words: dict[str, np.ndarray] = {}

    def word(self, token: str) -> np.ndarray:
        if token not in self.words:
            rng = np.random.default_rng(zlib.crc32(token.encode()))
            self.words[token] = rng.standard_normal(self.dim).astype(np.float32)
        return self.words[token]

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                out[row] += self.word(token)
        return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)

    def embed_query(self, text):
        return self.encode([text])[0]

    def embed_passages(self, texts):
        return self.encode(texts)


class CachedOnly(HashEmbedder):
    def embed_passages(self, texts):
        raise AssertionError("the vectors should have come from the cache")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        path = tmp_path_factory.mktemp("cache")
        mp.setenv("TK_RAG_CACHE", str(path))
        mp.delenv("QDRANT_URL", raising=False)
        yield path


@pytest.fixture(scope="module")
def hybrid(corpus, cache):
    return HybridRetriever(corpus, embedder=HashEmbedder())


def test_rrf_puts_items_high_in_both_rankings_first():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    assert [item for item, _ in fused] == [1, 3, 2, 4]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_every_paragraph_has_a_vector(hybrid):
    assert len(hybrid.vectors) == sum(len(a.paragraphs) for a in hybrid.articles)
    assert np.allclose(np.linalg.norm(hybrid.vectors, axis=1), 1.0, atol=1e-5)


def test_named_article_comes_first_then_fused_results(hybrid):
    hits = hybrid.search("что говорит статья 179 о преимущественном праве", top_k=3)
    assert hits[0].article.number == "179" and hits[0].matched_by == "reference"
    assert [h.matched_by for h in hits[1:]] == ["hybrid", "hybrid"]
    assert len({h.article.number for h in hits}) == 3


def test_passages_are_paragraphs_of_the_article_in_text_order(hybrid):
    for hit in hybrid.search(QUESTIONS[2], top_k=5, passages=2):
        paragraphs = hit.article.paragraphs
        assert hit.passages and all(p in paragraphs for p in hit.passages)
        positions = [paragraphs.index(p) for p in hit.passages]
        assert positions == sorted(positions)


def test_dense_only_mode_skips_bm25(corpus, cache):
    dense = HybridRetriever(corpus, embedder=HashEmbedder(), lexical=False)
    hits = dense.search(QUESTIONS[0], top_k=3)
    assert len(hits) == 3 and {h.matched_by for h in hits} == {"dense"}


def test_vectors_are_computed_once_and_cached(corpus, cache, hybrid):
    assert list(cache.glob(f"vectors-{hybrid.fingerprint}.npy"))
    again = HybridRetriever(corpus, embedder=CachedOnly())
    assert np.array_equal(again.vectors, hybrid.vectors)


def test_qdrant_finds_the_same_as_numpy(corpus, cache, hybrid):
    qdrant_client = pytest.importorskip("qdrant_client")
    in_qdrant = HybridRetriever(
        corpus, embedder=HashEmbedder(), qdrant_client=qdrant_client.QdrantClient(":memory:")
    )
    assert in_qdrant.store.name == "qdrant" and hybrid.store.name == "numpy"
    for question in QUESTIONS:
        vector = hybrid.embedder.embed_query(question)
        expected = hybrid.store.search(vector, 20)
        found = in_qdrant.store.search(vector, 20)
        assert [i for i, _ in found] == [i for i, _ in expected]
        assert np.allclose([s for _, s in found], [s for _, s in expected], atol=1e-5)
        assert [h.article.number for h in in_qdrant.search(question)] == [
            h.article.number for h in hybrid.search(question)
        ]


@pytest.mark.skipif(
    not os.environ.get("TK_RAG_TEST_MODEL"), reason="set TK_RAG_TEST_MODEL=1 to load the model"
)
def test_real_model_puts_the_right_paragraph_closer():
    from tk_rag.embeddings import Embedder

    embedder = Embedder()
    passages = embedder.embed_passages(
        [
            "Статья 96. Работа в ночное время\nНочное время - время с 22 часов до 6 часов.",
            "Статья 115. Продолжительность ежегодного основного оплачиваемого отпуска\n"
            "Ежегодный основной оплачиваемый отпуск предоставляется работникам продолжительностью 28 "
            "календарных дней.",
        ]
    )
    query = embedder.embed_query("Могут ли заставить работать ночью?")
    assert passages.shape == (2, embedder.dim)
    assert np.allclose(np.linalg.norm(passages, axis=1), 1.0, atol=1e-5)
    assert passages[0] @ query > passages[1] @ query
