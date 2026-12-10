from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re

import numpy as np

from .index_store import load_rows
from .llm import DeepSeekClient, LLMResult


@dataclass
class RetrievedChunk:
    chunk_id: str
    source: str
    title: str
    section: str
    content_type: str
    content: str
    score: float
    rerank_score: float | None = None


RAG_SYSTEM = (
    "Ты — RAG-ассистент по локальной базе документов. "
    "Отвечай только на основе фрагментов, которые даны в сообщении пользователя. "
    "Если во фрагментах нет ответа, прямо скажи: «В найденных фрагментах нет ответа». "
    "Не используй внешние знания и не выдумывай факты. "
    "В конце ответа укажи источники в формате [source · section]."
)

PLAIN_SYSTEM = (
    "Ты — обычный ассистент. Отвечай по своим общим знаниям. "
    "Не утверждай, что использовал локальную базу документов."
)


TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+")


def _terms(text: str) -> list[str]:
    terms = []
    for raw in TOKEN_RE.findall(text.lower()):
        if len(raw) < 2:
            continue
        terms.append(raw if "_" in raw or len(raw) <= 6 else raw[:6])
    return terms


def _lexical_scores(rows: list[dict[str, object]], query: str) -> list[float]:
    query_terms = _terms(query)
    if not query_terms:
        return [0.0] * len(rows)
    documents = [_terms(str(row["content"])) for row in rows]
    average_length = sum(len(document) for document in documents) / max(1, len(documents))
    document_frequency: dict[str, int] = {}
    for document in documents:
        for term in set(document):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    total = max(1, len(documents))
    scores: list[float] = []
    k1, b = 1.5, 0.75
    for document in documents:
        length = max(1, len(document))
        frequencies: dict[str, int] = {}
        for term in document:
            frequencies[term] = frequencies.get(term, 0) + 1
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            document_freq = document_frequency.get(term, 0)
            idf = math.log(1 + (total - document_freq + 0.5) / (document_freq + 0.5))
            score += idf * (frequency * (k1 + 1)) / (
                frequency + k1 * (1 - b + b * length / max(1.0, average_length))
            )
        scores.append(score)
    maximum = max(scores, default=0.0)
    if maximum <= 0:
        return [0.0] * len(rows)
    return [score / maximum for score in scores]


def retrieve(
    index_path: Path,
    model,
    query: str,
    top_k: int = 15,
) -> list[RetrievedChunk]:
    rows = load_rows(index_path)
    if not rows:
        return []
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0].astype(np.float32)
    lexical = _lexical_scores(rows, query)
    scored: list[tuple[float, dict[str, object]]] = []
    for index, row in enumerate(rows):
        vector = np.frombuffer(row["embedding"], dtype=np.float32)
        cosine = float(np.dot(query_vector, vector))
        score = cosine + 0.8 * lexical[index]
        scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        RetrievedChunk(
            chunk_id=str(row["chunk_id"]),
            source=str(row["source"]),
            title=str(row["title"]),
            section=str(row["section"]),
            content_type=str(row["content_type"]),
            content=str(row["content"]),
            score=round(score, 4),
        )
        for score, row in scored[: max(1, top_k)]
    ]


def retrieve_vector(
    index_path: Path,
    model,
    query: str,
    top_k: int = 15,
) -> list[RetrievedChunk]:
    rows = load_rows(index_path)
    if not rows:
        return []
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0].astype(np.float32)
    scored: list[tuple[float, dict[str, object]]] = []
    for row in rows:
        vector = np.frombuffer(row["embedding"], dtype=np.float32)
        scored.append((float(np.dot(query_vector, vector)), row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        RetrievedChunk(
            chunk_id=str(row["chunk_id"]),
            source=str(row["source"]),
            title=str(row["title"]),
            section=str(row["section"]),
            content_type=str(row["content_type"]),
            content=str(row["content"]),
            score=round(score, 4),
        )
        for score, row in scored[: max(1, top_k)]
    ]


def rewrite_query(client: DeepSeekClient, question: str) -> dict[str, object]:
    prompt = (
        "Перепиши вопрос пользователя в короткий поисковый запрос для локального индекса. "
        "Сохрани точные имена функций, флаги, коды ошибок, числа и пути. "
        "Не отвечай на вопрос. Верни только одну строку поискового запроса.\n\n"
        f"Вопрос: {question}"
    )
    try:
        result = client.chat(
            [
                {"role": "system", "content": "Ты улучшаешь поисковые запросы. Отвечай только запросом."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=100,
        )
        value = result.content.strip().strip('"').strip("'")
        if not value:
            value = question
        return {
            "query": value,
            "fallback": False,
            "request": result.request,
            "response": result.response,
        }
    except Exception as exc:
        return {"query": question, "fallback": True, "error": str(exc), "request": None, "response": None}


def apply_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    reranker,
    top_k: int,
    threshold: float,
) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
    if not chunks:
        return [], []
    pairs = [(query, chunk.content) for chunk in chunks]
    scores = np.asarray(reranker.predict(pairs), dtype=np.float32).reshape(-1)
    for chunk, score in zip(chunks, scores):
        chunk.rerank_score = float(score)
    kept = [chunk for chunk in chunks if chunk.rerank_score >= threshold]
    dropped = [chunk for chunk in chunks if chunk.rerank_score < threshold]
    kept.sort(key=lambda chunk: chunk.rerank_score or -1e9, reverse=True)
    return kept[: max(1, top_k)], dropped


def search_mode(
    index_path: Path,
    model,
    question: str,
    mode: str = "hybrid",
    top_k: int = 5,
    top_n: int = 20,
    threshold: float = -2.0,
    reranker=None,
    client: DeepSeekClient | None = None,
) -> dict[str, object]:
    rewrite = None
    search_query = question
    if mode.startswith("rewrite"):
        if client is None:
            raise ValueError("Для rewrite-режима нужен LLM-клиент")
        rewrite = rewrite_query(client, question)
        search_query = str(rewrite["query"])

    rerank = "rerank" in mode
    candidate_k = top_n if rerank else top_k
    if mode.startswith("vector") or mode == "rewrite_vector":
        candidates = retrieve_vector(index_path, model, search_query, candidate_k)
    else:
        candidates = retrieve(index_path, model, search_query, candidate_k)

    if rerank:
        if reranker is None:
            raise ValueError("Для режима с rerank нужна cross-encoder модель")
        after, dropped = apply_rerank(search_query, candidates, reranker, top_k, threshold)
    else:
        after = candidates[:top_k]
        dropped = []

    return {
        "mode": mode,
        "originalQuery": question,
        "searchQuery": search_query,
        "topN": len(candidates),
        "topK": len(after),
        "threshold": threshold,
        "before": candidates,
        "after": after,
        "dropped": dropped,
        "rewrite": rewrite,
    }


def build_rag_messages(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    context_parts = []
    for index, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[Фрагмент {index}]\n"
            f"source: {chunk.source}\n"
            f"section: {chunk.section}\n"
            f"chunk_id: {chunk.chunk_id}\n"
            f"---\n{chunk.content}"
        )
    context = "\n\n".join(context_parts) if context_parts else "(фрагменты не найдены)"
    user = (
        "Вопрос пользователя:\n"
        f"{question}\n\n"
        "Контекст из локального индекса:\n"
        f"{context}"
    )
    messages = [{"role": "system", "content": RAG_SYSTEM}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user})
    return messages


def build_plain_messages(
    question: str,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": PLAIN_SYSTEM}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})
    return messages


def _serialize_chunks(chunks: list[RetrievedChunk]) -> list[dict[str, object]]:
    return [
        {
            "chunk_id": chunk.chunk_id,
            "source": chunk.source,
            "title": chunk.title,
            "section": chunk.section,
            "content_type": chunk.content_type,
            "content": chunk.content,
            "score": chunk.score,
            "rerank_score": chunk.rerank_score,
        }
        for chunk in chunks
    ]


def ask(
    question: str,
    use_rag: bool,
    strategy: str,
    top_k: int,
    model,
    client: DeepSeekClient,
    index_path: Path,
    history: list[dict[str, str]] | None = None,
    mode: str = "hybrid",
    top_n: int = 20,
    threshold: float = -2.0,
    reranker=None,
) -> dict[str, object]:
    trace: dict[str, object] | None = None
    chunks: list[RetrievedChunk] = []
    if use_rag:
        trace = search_mode(
            index_path,
            model,
            question,
            mode=mode,
            top_k=top_k,
            top_n=top_n,
            threshold=threshold,
            reranker=reranker,
            client=client,
        )
        chunks = trace["after"]  # type: ignore[assignment]
        if not chunks:
            return {
                "answer": "В индексе нет подходящих фрагментов для ответа.",
                "mode": "rag",
                "searchMode": mode,
                "strategy": strategy,
                "topK": top_k,
                "retrieved": [],
                "retrieval": trace,
                "request": None,
                "response": None,
                "usage": {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0},
                "latencyMs": 0,
            }
        messages = build_rag_messages(question, chunks, history)
    else:
        messages = build_plain_messages(question, history)

    result: LLMResult = client.chat(messages)
    return {
        "answer": result.content,
        "mode": "rag" if use_rag else "plain",
        "searchMode": mode,
        "strategy": strategy,
        "topK": top_k,
        "retrieved": _serialize_chunks(chunks),
        "retrieval": {
            **trace,
            "before": _serialize_chunks(trace["before"]),  # type: ignore[index]
            "after": _serialize_chunks(trace["after"]),  # type: ignore[index]
            "dropped": _serialize_chunks(trace["dropped"]),  # type: ignore[index]
        }
        if trace
        else None,
        "request": result.request,
        "response": result.response,
        "usage": result.usage,
        "latencyMs": result.latency_ms,
    }