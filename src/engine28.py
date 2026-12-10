from __future__ import annotations

from pathlib import Path
from typing import Any

from .citations import SYSTEM, fallback_answer, parse_json, validate_citations
from .context import context_text, estimate_tokens, prepare_chunks
from .llm import DeepSeekClient, LLMError
from .rag import RetrievedChunk, search_mode

MIN_CONTEXT_SCORE = 0.25

PROMPT_TEMPLATES = {
    "strict": (
        "Верни JSON строго такого вида:\n"
        '{"answer":"...", "citations":[{"chunk_id":"...", "source":"...", '
        '"section":"...", "quote":"..."}], "insufficient":false, "clarification":""}\n'
        'Если ответа нет: insufficient=true, citations=[], answer="Не знаю...".\n'
        "Каждая цитата должна дословно входить в content соответствующего chunk_id.\n\n"
        "Вопрос: {question}\n\n"
        "Контекст:\n\n{context}"
    ),
    "compact": (
        "JSON: answer, citations[{chunk_id,source,section,quote}], insufficient, clarification. "
        "Только факты из контекста, quote — дословно. Нет ответа — insufficient=true.\n"
        "Вопрос: {question}\nКонтекст:\n{context}"
    ),
    "detailed": (
        "Ты — строгий RAG-ассистент. Сначала найди в контексте точные фрагменты, "
        "затем сформулируй краткий ответ только по ним. Не используй внешние знания.\n"
        "Верни JSON строго такого вида:\n"
        '{"answer":"...", "citations":[{"chunk_id":"...", "source":"...", '
        '"section":"...", "quote":"..."}], "insufficient":false, "clarification":""}\n'
        "Правила: answer отвечает на вопрос; citations содержат 1–3 проверяемые цитаты; "
        "quote обязан быть дословной подстрокой content; source и section копируются из контекста; "
        "если данных недостаточно — insufficient=true, citations=[], answer=\"Не знаю...\".\n\n"
        "Вопрос: {question}\n\n"
        "Контекст:\n\n{context}"
    ),
}


def _template(name: str) -> str:
    return PROMPT_TEMPLATES.get(name, PROMPT_TEMPLATES["strict"])


def _llm_metrics(response: Any, model: str, num_ctx: int, prompt_template: str) -> dict[str, Any]:
    return {
        "model": model,
        "num_ctx": num_ctx,
        "prompt_template": prompt_template,
        "latency_ms": getattr(response, "latency_ms", None),
        "first_token_ms": getattr(response, "first_token_ms", None),
        "usage": getattr(response, "usage", {}),
        "ollama": getattr(response, "response", {}),
    }


def _chunk_dict(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "source": chunk.source,
        "section": chunk.section,
        "content": chunk.content,
        "score": chunk.score,
        "rerank_score": chunk.rerank_score,
    }


def _serialize_trace(trace: dict[str, Any]) -> dict[str, Any]:
    return {
        "mode": trace.get("mode"),
        "originalQuery": trace.get("originalQuery"),
        "searchQuery": trace.get("searchQuery"),
        "topN": trace.get("topN"),
        "topK": trace.get("topK"),
        "before": [_chunk_dict(item) for item in trace.get("before", [])],
        "after": [_chunk_dict(item) for item in trace.get("after", [])],
        "dropped": [_chunk_dict(item) for item in trace.get("dropped", [])],
    }


def ask(
    question: str,
    *,
    embedder,
    model: str,
    index_path: Path,
    top_k: int = 5,
    mode: str = "compressed",
    context_mode: str = "compressed",
    budget_tokens: int = 2600,
    num_ctx: int = 8192,
    max_retries: int = 2,
    prompt_template: str = "strict",
    stream: bool = False,
    client=None,
) -> dict[str, Any]:
    trace = search_mode(
        index_path,
        embedder,
        question,
        mode="hybrid",
        top_k=top_k,
        top_n=max(20, top_k * 4),
        threshold=-2.0,
    )
    chunks: list[RetrievedChunk] = trace.get("after", [])  # type: ignore[assignment]
    if not chunks or max((chunk.score for chunk in chunks), default=0) < MIN_CONTEXT_SCORE:
        result = fallback_answer()
        result.update(
            {
                "retrieval": _serialize_trace(trace),
                "context": {"mode": context_mode, "chunks": 0, "tokens": 0},
                "retries": 0,
                "attempts": 1,
                "attempt_log": ["контекст не найден или score ниже порога"],
                "llm": {"model": model, "num_ctx": num_ctx, "prompt_template": prompt_template},
            }
        )
        return result

    prepared = prepare_chunks(
        chunks,
        question,
        mode=context_mode,
        budget_tokens=budget_tokens,
        per_chunk_tokens=max(160, budget_tokens // max(1, top_k)),
    )
    context = context_text(prepared)
    user = _template(prompt_template).replace("{question}", question).replace("{context}", context)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    client = client or DeepSeekClient(model=model, num_ctx=num_ctx)
    attempt_log: list[str] = []
    last_result: Any = None

    for attempt in range(max_retries + 1):
        try:
            response = client.chat(messages, temperature=0.0, max_tokens=1200, json_mode=True, stream=stream)
        except LLMError:
            raise
        parsed = parse_json(response.content)
        if parsed is None:
            error = "ответ модели не является JSON"
            attempt_log.append(error)
            last_result = response
            if attempt < max_retries:
                messages.extend(
                    [
                        {"role": "assistant", "content": response.content},
                        {
                            "role": "user",
                            "content": f"Исправь ответ. Ошибка: {error}. Верни только валидный JSON по схеме.",
                        },
                    ]
                )
                continue
            break

        answer = str(parsed.get("answer", "")).strip()
        citations = validate_citations(parsed.get("citations"), chunks)
        verified = [item for item in citations if item.get("verified")]
        insufficient = bool(parsed.get("insufficient", False))
        clarification = str(parsed.get("clarification", "")).strip()

        if insufficient and not verified:
            return {
                "answer": answer or "Не знаю. В предоставленном контексте нет достаточных данных для ответа.",
                "citations": [],
                "insufficient": True,
                "clarification": clarification,
                "retrieval": _serialize_trace(trace),
                "context": {
                    "mode": context_mode,
                    "chunks": len(prepared),
                    "tokens": sum(item["tokens"] for item in prepared),
                    "text": context,
                },
                "retries": attempt,
                "attempts": attempt + 1,
                "attempt_log": attempt_log,
                "usage": response.usage,
                "latency_ms": response.latency_ms,
                "llm": _llm_metrics(response, model, num_ctx, prompt_template),
            }

        if answer and verified and not insufficient:
            return {
                "answer": answer,
                "citations": citations,
                "insufficient": False,
                "clarification": clarification,
                "retrieval": _serialize_trace(trace),
                "context": {
                    "mode": context_mode,
                    "chunks": len(prepared),
                    "tokens": sum(item["tokens"] for item in prepared),
                    "text": context,
                },
                "retries": attempt,
                "attempts": attempt + 1,
                "attempt_log": attempt_log,
                "usage": response.usage,
                "latency_ms": response.latency_ms,
                "llm": _llm_metrics(response, model, num_ctx, prompt_template),
            }

        error = "нет подтверждённых цитат или пустой ответ"
        attempt_log.append(error)
        last_result = response
        if attempt < max_retries:
            messages.extend(
                [
                    {"role": "assistant", "content": response.content},
                    {
                        "role": "user",
                        "content": (
                            f"Ответ отклонён: {error}. "
                            "Используй только chunk_id из контекста, quote должен быть дословным. "
                            "Верни только JSON."
                        ),
                    },
                ]
            )

    result = fallback_answer()
    result.update(
        {
            "retrieval": _serialize_trace(trace),
            "context": {
                "mode": context_mode,
                "chunks": len(prepared),
                "tokens": sum(item["tokens"] for item in prepared),
                "text": context,
            },
            "retries": max_retries,
            "attempts": max_retries + 1,
            "attempt_log": attempt_log,
            "rawAnswer": getattr(last_result, "content", ""),
            "llm": _llm_metrics(last_result, model, num_ctx, prompt_template) if last_result else {"model": model, "num_ctx": num_ctx, "prompt_template": prompt_template},
        }
    )
    return result
