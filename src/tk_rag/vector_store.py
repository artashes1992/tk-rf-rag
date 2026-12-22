"""Where the paragraph vectors live: a numpy matrix in process, or a Qdrant collection.

Both return the same thing for the same query: (row id, cosine similarity), best first.
2.8k vectors of 384 floats fit in 4 MB, so exact search in numpy is the default; Qdrant is
there for a deployment that keeps its vectors in a database (docker-compose.yml runs one).
"""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np


class VectorStore(Protocol):
    name: str

    def search(self, vector: np.ndarray, limit: int) -> list[tuple[int, float]]: ...


class NumpyStore:
    """Exact cosine search: the vectors are unit length, so a dot product is the cosine."""

    name = "numpy"

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = vectors

    def search(self, vector: np.ndarray, limit: int) -> list[tuple[int, float]]:
        scores = self.vectors @ vector
        limit = min(limit, len(scores))
        top = np.argpartition(-scores, limit - 1)[:limit]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(i), float(scores[i])) for i in top]


class QdrantStore:
    """The same search in a Qdrant collection, filled from the vectors on first use.

    The collection name carries the fingerprint of the model and the texts, so a new model
    or a new edition of the Code gets a new collection instead of mixing with the old one.
    """

    name = "qdrant"

    def __init__(self, client, collection: str, vectors: np.ndarray, payloads: list[dict]) -> None:
        from qdrant_client import models

        self.client = client
        self.collection = collection
        if not client.collection_exists(collection) or client.count(collection).count != len(vectors):
            if client.collection_exists(collection):
                client.delete_collection(collection)
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
            )
            client.upload_collection(
                collection, vectors, payload=payloads, ids=range(len(vectors)), batch_size=512, wait=True
            )

    def search(self, vector: np.ndarray, limit: int) -> list[tuple[int, float]]:
        response = self.client.query_points(
            self.collection, query=vector.tolist(), limit=limit, with_payload=False
        )
        return [(int(point.id), float(point.score)) for point in response.points]


def make_store(vectors: np.ndarray, payloads: list[dict], fingerprint: str, client=None) -> VectorStore:
    """Qdrant with the given client or at QDRANT_URL (QDRANT_API_KEY optional), numpy otherwise."""
    url = os.environ.get("QDRANT_URL")
    if client is None and not url:
        return NumpyStore(vectors)
    if client is None:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY") or None)
    return QdrantStore(client, f"tk_rf_rag_{fingerprint}", vectors, payloads)
