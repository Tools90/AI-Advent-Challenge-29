from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from .llm import DeepSeekClient
from .rag import RetrievedChunk, search_mode

SYSTEM = (
    "Ты — RAG-ассистент с обязательными цитатами. "
    "Верни только валидный JSON без markdown и пояснений. "
    "Используй только переданные фрагменты. Если в них нет ответа, поставь insufficient=true. "
    "Каждая цитата должна быть дословной подстрокой content указанного chunk_id. "
    "Не придумывай source, section, chunk_id или цитату."
)

MIN_CONTEXT_SCORE = 0.25


def normalize_quote(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\u00a0", " ")
    value = value.replace("`", "")
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"[.!?]+$", "", value)
    return value.strip()


def parse_json(content: str) -> dict[str, object] | None:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None


def validate_citations(
    raw_citations: object,
    chunks: list[RetrievedChunk],
) -> list[dict[str, object]]:
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if not isinstance(raw_citations, list):
        return []
    validated = []
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        chunk_id = str(item.get("chunk_id", ""))
        quote = str(item.get("quote", ""))
        chunk = by_id.get(chunk_id)
        source = str(item.get("source", ""))
        section = str(item.get("section", ""))
        if chunk is None:
            validated.append(
                {
                    "chunk_id": chunk_id,
                    "source": source,
                    "section": section,
                    "quote": quote,
                    "verified": False,
                    "reason": "chunk_id не найден",
                }
            )
            continue
        quote_norm = normalize_quote(quote)
        content_norm = normalize_quote(chunk.content)
        verified = bool(quote_norm) and quote_norm in content_norm
        source_ok = not source or source == chunk.source
        section_ok = not section or section == chunk.section
        reason = ""
        if not verified:
            reason = "цитата не найдена дословно"
        elif not source_ok:
            reason = "source не совпадает с чанком"
        elif not section_ok:
            reason = "section не совпадает с чанком"
        validated.append(
            {
                "chunk_id": chunk_id,
                "source": chunk.source,
                "section": chunk.section,
                "quote": quote,
                "verified": verified and source_ok and section_ok,
                "reason": reason,
            }
        )
    return validated


def serialize_trace(trace: dict[str, object]) -> dict[str, object]:
    return {
        **trace,
        "before": _serialize(trace["before"]),  # type: ignore[index]
        "after": _serialize(trace["after"]),  # type: ignore[index]
        "dropped": _serialize(trace["dropped"]),  # type: ignore[index]
    }


def fallback_answer() -> dict[str, object]:
    return {
        "answer": "Не знаю. В найденных фрагментах нет достаточных данных для ответа.",
        "citations": [],
        "insufficient": True,
        "clarification": "Уточните, пожалуйста, о каком документе, проекте или версии речь.",
    }


def answer_with_citations(
    question: str,
    use_rag: bool,
    strategy: str,
    top_k: int,
    model,
    client: DeepSeekClient,
    index_path: Path,
    mode: str = "hybrid",
    top_n: int = 20,
    threshold: float = -2.0,
    reranker=None,
    history: list[dict[str, str]] | None = None,
) -> dict[str, object]:
    if not use_rag:
        result = client.chat([{"role": "user", "content": question}], max_tokens=900)
        return {
            "answer": result.content,
            "citations": [],
            "insufficient": False,
            "clarification": "",
            "retrieval": None,
            "request": result.request,
            "response": result.response,
            "usage": result.usage,
            "latencyMs": result.latency_ms,
        }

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
    chunks: list[RetrievedChunk] = trace["after"]  # type: ignore[assignment]
    if not chunks or max(chunk.score for chunk in chunks) < MIN_CONTEXT_SCORE:
        fallback = fallback_answer()
        fallback.update({"retrieval": serialize_trace(trace), "request": None, "response": None,
                         "usage": {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0},
                         "latencyMs": 0})
        return fallback

    context_parts = []
    for chunk in chunks:
        context_parts.append(
            f"chunk_id: {chunk.chunk_id}\n"
            f"source: {chunk.source}\n"
            f"section: {chunk.section}\n"
            f"content:\n{chunk.content}"
        )
    user = (
        "Верни JSON строго такого вида:\n"
        '{"answer":"...", "citations":[{"chunk_id":"...", "source":"...", '
        '"section":"...", "quote":"..."}], "insufficient":false, "clarification":""}\n'
        "Если ответа нет: insufficient=true, citations=[], answer=\"Не знаю...\".\n"
        "Цитата должна быть дословным фрагментом content соответствующего chunk_id.\n\n"
        f"Вопрос: {question}\n\n"
        "Фрагменты:\n\n" + "\n\n".join(context_parts)
    )
    messages = [{"role": "system", "content": SYSTEM}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user})
    result = client.chat(messages, max_tokens=1400)
    parsed = parse_json(result.content)
    if parsed is None:
        fallback = fallback_answer()
        fallback.update(
            {
                "retrieval": serialize_trace(trace),
                "request": result.request,
                "response": result.response,
                "usage": result.usage,
                "latencyMs": result.latency_ms,
                "rawAnswer": result.content,
            }
        )
        return fallback

    answer = str(parsed.get("answer", "")).strip()
    citations = validate_citations(parsed.get("citations"), chunks)
    insufficient = bool(parsed.get("insufficient", False))
    clarification = str(parsed.get("clarification", "")).strip()
    verified = [citation for citation in citations if citation.get("verified")]
    if insufficient or not answer or not verified:
        fallback = fallback_answer()
        fallback.update(
            {
                "retrieval": serialize_trace(trace),
                "citations": citations,
                "request": result.request,
                "response": result.response,
                "usage": result.usage,
                "latencyMs": result.latency_ms,
                "rawAnswer": result.content,
                "clarification": clarification,
            }
        )
        return fallback

    return {
        "answer": answer,
        "citations": citations,
        "insufficient": False,
        "clarification": clarification,
        "retrieval": {
            **trace,
            "before": _serialize(trace["before"]),
            "after": _serialize(trace["after"]),
            "dropped": _serialize(trace["dropped"]),
        },
        "request": result.request,
        "response": result.response,
        "usage": result.usage,
        "latencyMs": result.latency_ms,
    }


def _serialize(chunks: list[RetrievedChunk]) -> list[dict[str, object]]:
    return [
        {
            "chunk_id": chunk.chunk_id,
            "source": chunk.source,
            "section": chunk.section,
            "content": chunk.content,
            "score": chunk.score,
            "rerank_score": chunk.rerank_score,
        }
        for chunk in chunks
    ]
