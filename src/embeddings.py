from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from sentence_transformers import SentenceTransformer

from .chunking import Chunk

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def load_model(name: str = MODEL_NAME) -> SentenceTransformer:
    model = SentenceTransformer(name)
    model.max_seq_length = 512
    return model


def count_tokens(model: SentenceTransformer, chunks: list[Chunk]) -> None:
    tokenizer = model.tokenizer
    for chunk in chunks:
        chunk.token_count = len(tokenizer.encode(chunk.content, add_special_tokens=False))


def embed_chunks(model: SentenceTransformer, chunks: list[Chunk], batch_size: int = 32) -> np.ndarray:
    texts = [chunk.content for chunk in chunks]
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=os.getenv("RAG_PROGRESS", "1") != "0",
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.astype(np.float32)
