from __future__ import annotations

import re
from typing import Any

from .rag import RetrievedChunk

TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9_./:-]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def estimate_tokens(text: str) -> int:
    # Conservative approximation for mixed Russian/code text.
    return max(1, len(text) // 3)


def _terms(text: str) -> set[str]:
    return {item.lower() for item in TOKEN_RE.findall(text) if len(item) > 2}


def _split(text: str) -> list[str]:
    parts = [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]
    return parts or [text.strip()]


def _compress_one(chunk: RetrievedChunk, question: str, budget_tokens: int) -> str:
    sentences = _split(chunk.content)
    if not sentences:
        return chunk.content
    query_terms = _terms(question + " " + chunk.section + " " + chunk.title)
    scored = []
    for index, sentence in enumerate(sentences):
        terms = _terms(sentence)
        overlap = len(terms & query_terms)
        technical = sum(1 for term in terms if any(char.isdigit() for char in term) or "_" in term or "/" in term)
        score = overlap * 3 + technical + (1 if index == 0 else 0)
        scored.append((score, index, sentence))
    keep: set[int] = set()
    used = 0
    for _, index, sentence in sorted(scored, reverse=True):
        cost = estimate_tokens(sentence)
        if used + cost > max(80, budget_tokens):
            continue
        keep.add(index)
        used += cost
        if used >= budget_tokens:
            break
    if not keep:
        return chunk.content[: max(300, budget_tokens * 3)]
    return " ".join(sentences[index] for index in sorted(keep))


def prepare_chunks(
    chunks: list[RetrievedChunk],
    question: str,
    *,
    mode: str = "compressed",
    budget_tokens: int = 2600,
    per_chunk_tokens: int = 520,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in chunks:
        key = re.sub(r"\s+", " ", chunk.content.strip().lower())[:500]
        if key in seen:
            continue
        seen.add(key)
        if mode == "raw":
            text = chunk.content
        elif mode == "truncate":
            text = chunk.content[: max(500, per_chunk_tokens * 3)]
        else:
            text = _compress_one(chunk, question, per_chunk_tokens)
        if not text.strip():
            continue
        cost = estimate_tokens(text)
        if prepared and sum(item["tokens"] for item in prepared) + cost > budget_tokens:
            continue
        prepared.append({"chunk": chunk, "text": text, "tokens": cost})
    return prepared


def context_text(prepared: list[dict[str, Any]]) -> str:
    parts = []
    for item in prepared:
        chunk: RetrievedChunk = item["chunk"]
        parts.append(
            f"chunk_id: {chunk.chunk_id}\n"
            f"source: {chunk.source}\n"
            f"section: {chunk.section}\n"
            f"content:\n{item['text']}"
        )
    return "\n\n".join(parts)
