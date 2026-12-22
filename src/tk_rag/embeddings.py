"""Sentence embeddings on ONNX Runtime: no torch, no API key, no network after the first download.

The model is intfloat/multilingual-e5-small (MIT license, 118M parameters, 384 dimensions), run
from the ONNX export in its own repository, pinned to a commit. e5 models are trained with the
prefixes "query: " and "passage: ", use mean pooling over the tokens and compare by cosine.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_FILE = "onnx/model.onnx"
TOKENIZER_FILE = "tokenizer.json"
MAX_TOKENS = 512
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


def model_files(model_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Paths to the ONNX model and tokenizer: from model_dir, or downloaded once into the HF cache."""
    model_dir = model_dir or os.environ.get("TK_RAG_MODEL_DIR")
    if model_dir:
        root = Path(model_dir)
        return root / MODEL_FILE, root / TOKENIZER_FILE
    from huggingface_hub import hf_hub_download

    return (
        Path(hf_hub_download(MODEL_ID, MODEL_FILE, revision=MODEL_REVISION)),
        Path(hf_hub_download(MODEL_ID, TOKENIZER_FILE, revision=MODEL_REVISION)),
    )


class Embedder:
    """Turns texts into L2-normalized float32 vectors, the same as sentence-transformers would."""

    name = f"{MODEL_ID}@{MODEL_REVISION[:12]}"
    dim = 384

    def __init__(self, model_dir: str | Path | None = None, threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Padding, Tokenizer, Truncation

        model_path, tokenizer_path = model_files(model_dir)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path)).compile()
        pad_id = self.tokenizer.token_to_id("<pad>")
        self.padding = Padding(pad_id=pad_id, pad_token="<pad>")
        self.truncation = Truncation(max_length=MAX_TOKENS)
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        # Similar lengths in one batch waste less time on padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            encodings = self.tokenizer.encode_batch(
                [texts[i] for i in batch], padding=self.padding, truncation=self.truncation
            )
            ids = np.array([e.ids for e in encodings], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feed)[0]
            # Mean over real tokens only, then unit length, as in the model's pooling config.
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
            pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
            out[batch] = pooled
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self.encode([QUERY_PREFIX + text])[0]

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self.encode([PASSAGE_PREFIX + t for t in texts])
