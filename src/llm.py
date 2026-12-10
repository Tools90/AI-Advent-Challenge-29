from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import DEFAULT_MODEL, OLLAMA_URL


@dataclass
class LLMResult:
    content: str
    usage: dict[str, int]
    latency_ms: int
    request: dict[str, Any]
    response: dict[str, Any] = field(default_factory=dict)
    first_token_ms: int | None = None


class LLMError(RuntimeError):
    pass


class DeepSeekClient:
    """Local Ollama client with optional streaming and first-token timing."""

    def __init__(self, model: str = DEFAULT_MODEL, num_ctx: int = 8192) -> None:
        self.model = model
        self.num_ctx = num_ctx

    @property
    def configured(self) -> bool:
        return True

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 900,
        json_mode: bool = False,
        stream: bool = False,
    ) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": "5m",
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        if stream:
            return self._chat_stream(payload)
        return self._chat_once(payload)

    def _chat_once(self, payload: dict[str, Any]) -> LLMResult:
        started = time.perf_counter()
        try:
            with httpx.Client(timeout=httpx.Timeout(10.0, read=900.0, write=30.0)) as client:
                response = client.post(f"{OLLAMA_URL}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500]
            raise LLMError(f"Ollama HTTP {exc.response.status_code}: {body}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama недоступна: {str(exc).strip() or type(exc).__name__}") from exc

        latency = int((time.perf_counter() - started) * 1000)
        message = data.get("message") or {}
        prompt_count = int(data.get("prompt_eval_count") or 0)
        output_count = int(data.get("eval_count") or 0)
        return LLMResult(
            content=str(message.get("content") or "").strip(),
            usage={
                "promptTokens": prompt_count,
                "completionTokens": output_count,
                "totalTokens": prompt_count + output_count,
            },
            latency_ms=latency,
            request=payload,
            response=data,
            first_token_ms=None,
        )

    def _chat_stream(self, payload: dict[str, Any]) -> LLMResult:
        started = time.perf_counter()
        first_token_ms: int | None = None
        parts: list[str] = []
        final: dict[str, Any] = {}
        try:
            with httpx.Client(timeout=httpx.Timeout(10.0, read=900.0, write=30.0)) as client:
                with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if data.get("error"):
                            raise LLMError(f"Ollama: {data['error']}")
                        message = data.get("message") or {}
                        piece = str(message.get("content") or "")
                        if piece:
                            if first_token_ms is None:
                                first_token_ms = int((time.perf_counter() - started) * 1000)
                            parts.append(piece)
                        if data.get("done"):
                            final = data
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500]
            raise LLMError(f"Ollama HTTP {exc.response.status_code}: {body}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama недоступна: {str(exc).strip() or type(exc).__name__}") from exc

        latency = int((time.perf_counter() - started) * 1000)
        prompt_count = int(final.get("prompt_eval_count") or 0)
        output_count = int(final.get("eval_count") or 0)
        final.setdefault("first_token_ms", first_token_ms)
        return LLMResult(
            content="".join(parts).strip(),
            usage={
                "promptTokens": prompt_count,
                "completionTokens": output_count,
                "totalTokens": prompt_count + output_count,
            },
            latency_ms=latency,
            request=payload,
            response=final,
            first_token_ms=first_token_ms,
        )
