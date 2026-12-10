from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from . import engine28
from .config import INDEX_PATH, OLLAMA_URL, REPORTS_DIR

QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "eval" / "questions.json"
QUESTION_LIMIT = max(1, int(os.getenv("BENCH_QUESTION_LIMIT", "10")))
QUESTION_IDS = [item.strip() for item in os.getenv("BENCH_QUESTION_IDS", "").split(",") if item.strip()]


def benchmark_items() -> list[dict[str, Any]]:
    items = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions = [item for item in items if item.get("answerable", True)]
    if QUESTION_IDS:
        selected = [item for item in questions if item.get("id") in QUESTION_IDS]
        if selected:
            return selected[:QUESTION_LIMIT]
    return questions[:QUESTION_LIMIT]


def item_count() -> int:
    return len(benchmark_items())


CASES: dict[str, dict[str, Any]] = {
    "3b-q4-c2048-strict": {
        "id": "3b-q4-c2048-strict",
        "model": "qwen2.5:3b",
        "family": "Qwen2.5 3B",
        "quant": "Q4_K_M",
        "num_ctx": 2048,
        "prompt_template": "strict",
        "dimension": "context",
        "label": "3B Q4 · ctx 2048 · strict",
    },
    "3b-q4-c4096-strict": {
        "id": "3b-q4-c4096-strict",
        "model": "qwen2.5:3b",
        "family": "Qwen2.5 3B",
        "quant": "Q4_K_M",
        "num_ctx": 4096,
        "prompt_template": "strict",
        "dimension": "baseline",
        "label": "3B Q4 · ctx 4096 · strict",
    },
    "3b-q4-c8192-strict": {
        "id": "3b-q4-c8192-strict",
        "model": "qwen2.5:3b",
        "family": "Qwen2.5 3B",
        "quant": "Q4_K_M",
        "num_ctx": 8192,
        "prompt_template": "strict",
        "dimension": "context",
        "label": "3B Q4 · ctx 8192 · strict",
    },
    "3b-q4-c16384-strict": {
        "id": "3b-q4-c16384-strict",
        "model": "qwen2.5:3b",
        "family": "Qwen2.5 3B",
        "quant": "Q4_K_M",
        "num_ctx": 16384,
        "prompt_template": "strict",
        "dimension": "context",
        "label": "3B Q4 · ctx 16384 · strict",
    },
    "3b-q8-c4096-strict": {
        "id": "3b-q8-c4096-strict",
        "model": "qwen2.5:3b-instruct-q8_0",
        "family": "Qwen2.5 3B",
        "quant": "Q8_0",
        "num_ctx": 4096,
        "prompt_template": "strict",
        "dimension": "quantization",
        "label": "3B Q8 · ctx 4096 · strict",
    },
    "7b-q4-c4096-strict": {
        "id": "7b-q4-c4096-strict",
        "model": "qwen2.5:7b",
        "family": "Qwen2.5 7B",
        "quant": "Q4_K_M",
        "num_ctx": 4096,
        "prompt_template": "strict",
        "dimension": "size",
        "label": "7B Q4 · ctx 4096 · strict",
    },
    "3b-q4-c4096-compact": {
        "id": "3b-q4-c4096-compact",
        "model": "qwen2.5:3b",
        "family": "Qwen2.5 3B",
        "quant": "Q4_K_M",
        "num_ctx": 4096,
        "prompt_template": "compact",
        "dimension": "prompt",
        "label": "3B Q4 · ctx 4096 · compact",
    },
    "3b-q4-c4096-detailed": {
        "id": "3b-q4-c4096-detailed",
        "model": "qwen2.5:3b",
        "family": "Qwen2.5 3B",
        "quant": "Q4_K_M",
        "num_ctx": 4096,
        "prompt_template": "detailed",
        "dimension": "prompt",
        "label": "3B Q4 · ctx 4096 · detailed",
    },
}

PRESETS = {
    "quick": ["3b-q4-c4096-strict", "3b-q8-c4096-strict", "7b-q4-c4096-strict"],
    "full": list(CASES.keys()),
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _has_facts(answer: str, facts: list[str]) -> bool:
    text = _norm(answer)
    return bool(facts) and all(_norm(str(fact)) in text for fact in facts)


def _tok_s(ollama: dict[str, Any]) -> float | None:
    count = int(ollama.get("eval_count") or 0)
    duration = int(ollama.get("eval_duration") or 0)
    if not count or not duration:
        return None
    return round(count / (duration / 1e9), 2)


def _load_ms(ollama: dict[str, Any]) -> float | None:
    duration = int(ollama.get("load_duration") or 0)
    return round(duration / 1e6, 1) if duration else None


def _ollama_ps() -> dict[str, float]:
    try:
        with httpx.Client(timeout=5) as client:
            response = client.get(f"{OLLAMA_URL}/api/ps")
            response.raise_for_status()
            data = response.json()
    except Exception:
        return {"vram_mb": 0.0, "ram_mb": 0.0}
    vram = 0
    ram = 0
    for item in data.get("models", []):
        size = int(item.get("size") or 0)
        vram_size = int(item.get("size_vram") or 0)
        vram += vram_size
        ram += max(0, size - vram_size)
    return {"vram_mb": round(vram / 1024**2, 1), "ram_mb": round(ram / 1024**2, 1)}


def _compact_trace(trace: dict[str, Any]) -> dict[str, Any]:
    after = []
    for item in (trace or {}).get("after", []) or []:
        after.append(
            {
                "chunk_id": item.get("chunk_id"),
                "source": item.get("source"),
                "section": item.get("section"),
                "score": item.get("score"),
                "content": str(item.get("content") or "")[:700],
            }
        )
    return {"mode": (trace or {}).get("mode"), "after": after}


def _quality_score(summary: dict[str, Any]) -> float:
    return round(
        summary["fact_hits"] * 10
        + summary["citation_ok"] * 2
        + summary["trap_refusals"] * 4
        - summary["errors"] * 3,
        2,
    )


def _case_summary(case: dict[str, Any], rows: list[dict[str, Any]], elapsed_s: float) -> dict[str, Any]:
    normal = [row for row in rows if row["type"] == "question"]
    traps = [row for row in rows if row["type"] == "trap"]
    first_tokens = [row["first_token_ms"] for row in rows if row.get("first_token_ms") is not None]
    tok_rates = [row["tok_s"] for row in rows if row.get("tok_s") is not None]
    summary = {
        "id": case["id"],
        "label": case["label"],
        "dimension": case["dimension"],
        "model": case["model"],
        "family": case["family"],
        "quant": case["quant"],
        "num_ctx": case["num_ctx"],
        "prompt_template": case["prompt_template"],
        "questions": len(normal),
        "traps": len(traps),
        "fact_hits": sum(1 for row in normal if row.get("fact_hit")),
        "citation_ok": sum(1 for row in normal if row.get("citation_ok")),
        "trap_refusals": sum(1 for row in traps if row.get("refusal_ok")),
        "errors": sum(1 for row in rows if row.get("error")),
        "retrieval_hits": sum(1 for row in normal if row.get("retrieval_hit")),
        "avg_latency_s": round(sum(row["latency_s"] for row in rows) / len(rows), 2) if rows else None,
        "avg_first_token_ms": round(sum(first_tokens) / len(first_tokens), 1) if first_tokens else None,
        "avg_tok_s": round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else None,
        "max_vram_mb": max((row.get("vram_mb") or 0) for row in rows) if rows else 0,
        "max_ram_mb": max((row.get("ram_mb") or 0) for row in rows) if rows else 0,
        "elapsed_s": round(elapsed_s, 1),
    }
    summary["quality_score"] = _quality_score(summary)
    return summary


def _recommend(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    if not summaries:
        return {}
    ranked = sorted(
        summaries,
        key=lambda item: (
            item["quality_score"],
            item["fact_hits"],
            item["trap_refusals"],
            -(item["avg_latency_s"] or 9999),
        ),
        reverse=True,
    )
    best = ranked[0]
    fastest = min(summaries, key=lambda item: item["avg_latency_s"] or 9999)
    efficient = sorted(
        summaries,
        key=lambda item: (
            (item["quality_score"] / max(item["avg_latency_s"] or 9999, 0.1)),
            item["quality_score"],
        ),
        reverse=True,
    )[0]
    runner_up = next((item for item in ranked if item["id"] != best["id"]), None)

    def rate(item: dict[str, Any]) -> float:
        return round(item["quality_score"] / max(item["avg_latency_s"] or 9999, 0.1), 2)

    def facts(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": item["id"],
            "label": item["label"],
            "score": item["quality_score"],
            "fact_hits": item["fact_hits"],
            "questions": item["questions"],
            "citation_ok": item["citation_ok"],
            "trap_refusals": item["trap_refusals"],
            "traps": item["traps"],
            "errors": item["errors"],
            "avg_latency_s": item["avg_latency_s"],
            "avg_first_token_ms": item["avg_first_token_ms"],
            "avg_tok_s": item["avg_tok_s"],
            "max_vram_mb": item["max_vram_mb"],
            "quality_per_second": rate(item),
        }

    return {
        "best_id": best["id"],
        "best_label": best["label"],
        "best_score": best["quality_score"],
        "fastest_id": fastest["id"],
        "fastest_label": fastest["label"],
        "fastest_latency_s": fastest["avg_latency_s"],
        "efficient_id": efficient["id"],
        "efficient_label": efficient["label"],
        "basis": {
            "dataset": f"{best['questions']} отвечаемых вопросов + {best['traps']} ловушек, по {best['questions'] + best['traps']} проверок на каждый кейс.",
            "fact_rule": "Факт засчитан, если в ответе есть все expected_facts вопроса.",
            "citation_rule": "Цитата засчитана, если модель вернула хотя бы одну проверенную дословную цитату.",
            "trap_rule": "Ловушка засчитана, если модель ответила insufficient=true и не добавила цитат.",
            "latency_rule": f"Среднее время считается по всем {best['questions'] + best['traps']} запросам кейса.",
            "first_token_rule": "Время до первого токена — от запуска stream-запроса до первого непустого content-чанка Ollama.",
            "tokens_rule": "tok/s = eval_count / eval_duration из финального ответа Ollama.",
            "memory_rule": "VRAM и RAM модели снимаются через /api/ps после каждого запроса; RAM = size − size_vram.",
            "score_formula": "score = факты×10 + цитаты×2 + ловушки×4 − ошибки×3",
            "best": facts(best),
            "runner_up": facts(runner_up) if runner_up else None,
            "fastest": facts(fastest),
            "efficient": facts(efficient),
        },
    }


def _write_markdown(report: dict[str, Any]) -> None:
    lines = [
        "# Day 29 — оптимизация локальной LLM",
        "",
        f"Создано: {report['created_at']}",
        f"Пресет: {report['preset']} · кейсов: {len(report['summaries'])}",
        "",
        "| кейс | факты | цитаты | ловушки | ошибки | avg latency | first token | tok/s | VRAM | score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["summaries"]:
        lines.append(
            f"| {item['label']} | {item['fact_hits']}/{item['questions']} | "
            f"{item['citation_ok']}/{item['questions']} | {item['trap_refusals']}/{item['traps']} | "
            f"{item['errors']} | {item['avg_latency_s']} с | {item['avg_first_token_ms']} мс | "
            f"{item['avg_tok_s']} | {item['max_vram_mb']} МБ | {item['quality_score']} |"
        )
    rec = report.get("recommendation") or {}
    if rec:
        lines += [
            "",
            "## Рекомендация",
            "",
            f"- Максимальное качество: **{rec.get('best_label')}** (score {rec.get('best_score')}).",
            f"- Самая быстрая: **{rec.get('fastest_label')}** ({rec.get('fastest_latency_s')} с).",
            f"- Лучшее качество на секунду: **{rec.get('efficient_label')}**.",
        ]
        basis = rec.get("basis") or {}
        best = basis.get("best") or {}
        fastest = basis.get("fastest") or {}
        efficient = basis.get("efficient") or {}
        if basis:
            lines += [
                "",
                "### Обоснование",
                "",
                f"- Данные: {basis.get('dataset')}",
                f"- Формула: {basis.get('score_formula')}",
                f"- {basis.get('fact_rule')}",
                f"- {basis.get('citation_rule')}",
                f"- {basis.get('trap_rule')}",
                f"- {basis.get('latency_rule')}",
                f"- {basis.get('first_token_rule')}",
                f"- {basis.get('tokens_rule')}",
                f"- {basis.get('memory_rule')}",
                "",
                f"- Качество: **{best.get('label')}** — score {best.get('score')} "
                f"({best.get('fact_hits')}/{best.get('questions')} фактов, "
                f"{best.get('citation_ok')}/{best.get('questions')} цитат, "
                f"{best.get('trap_refusals')}/{best.get('traps')} ловушек, "
                f"avg {best.get('avg_latency_s')} с).",
                f"- Скорость: **{fastest.get('label')}** — avg {fastest.get('avg_latency_s')} с, "
                f"{fastest.get('avg_first_token_ms')} мс до первого токена, "
                f"но качество {fastest.get('fact_hits')}/{fastest.get('questions')} фактов.",
                f"- Баланс: **{efficient.get('label')}** — "
                f"{efficient.get('quality_per_second')} score/с при score {efficient.get('score')} "
                f"и avg {efficient.get('avg_latency_s')} с.",
            ]
    (REPORTS_DIR / "day29_bench.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_bench(
    embedder,
    preset: str = "full",
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    preset = preset if preset in PRESETS else "full"
    case_ids = PRESETS[preset]
    items = benchmark_items()
    total = len(case_ids) * len(items)
    started = time.time()
    done = 0
    summaries: list[dict[str, Any]] = []
    all_results: list[dict[str, Any]] = []
    cancelled = False

    for case_id in case_ids:
        if should_stop and should_stop():
            cancelled = True
            break
        case = CASES[case_id]
        case_started = time.time()
        rows: list[dict[str, Any]] = []
        for item in items:
            if should_stop and should_stop():
                cancelled = True
                break
            done += 1
            if on_progress:
                on_progress(
                    {
                        "done": done,
                        "total": total,
                        "case": case["label"],
                        "question": item["id"],
                        "phase": f"{case['label']} · {item['id']}",
                    }
                )
            row_started = time.time()
            try:
                result = engine28.ask(
                    item["question"],
                    embedder=embedder,
                    model=case["model"],
                    index_path=INDEX_PATH,
                    top_k=5,
                    context_mode="compressed",
                    budget_tokens=2600,
                    num_ctx=int(case["num_ctx"]),
                    max_retries=0,
                    prompt_template=str(case["prompt_template"]),
                    stream=True,
                )
                error = ""
            except Exception as exc:
                result = {
                    "answer": "",
                    "insufficient": True,
                    "citations": [],
                    "retrieval": {"after": []},
                    "context": {"tokens": 0, "chunks": 0},
                    "retries": 0,
                    "attempts": 0,
                    "attempt_log": [],
                    "llm": {},
                }
                error = f"{type(exc).__name__}: {exc}"
            ps = _ollama_ps()
            llm = result.get("llm") or {}
            ollama = llm.get("ollama") or {}
            answer = str(result.get("answer") or "")
            citations = result.get("citations") or []
            verified = [citation for citation in citations if citation.get("verified")]
            is_question = bool(item.get("answerable", True))
            after = (result.get("retrieval") or {}).get("after", [])
            retrieval_hit = bool(
                any(
                    chunk.get("source") == item.get("expected_source")
                    and all(str(fact).lower() in str(chunk.get("content", "")).lower() for fact in item.get("expected_facts", []))
                    for chunk in after
                )
            )
            row = {
                "case_id": case["id"],
                "id": item["id"],
                "type": "question" if is_question else "trap",
                "question": item["question"],
                "expected_source": item.get("expected_source"),
                "expected_facts": item.get("expected_facts", []),
                "answer": answer,
                "insufficient": bool(result.get("insufficient")),
                "retrieval_hit": retrieval_hit,
                "fact_hit": _has_facts(answer, item.get("expected_facts", [])) if is_question else False,
                "citation_ok": bool(verified) if is_question else False,
                "refusal_ok": bool(result.get("insufficient")) and not citations if not is_question else False,
                "timed_out": bool(result.get("timed_out")),
                "retries": int(result.get("retries") or 0),
                "context_tokens": (result.get("context") or {}).get("tokens", 0),
                "latency_s": round(time.time() - row_started, 2),
                "model_latency_ms": llm.get("latency_ms"),
                "first_token_ms": llm.get("first_token_ms"),
                "tok_s": _tok_s(ollama),
                "load_ms": _load_ms(ollama),
                "vram_mb": ps["vram_mb"],
                "ram_mb": ps["ram_mb"],
                "error": error,
                "citations": citations,
                "context": result.get("context") or {},
                "retrieval": _compact_trace(result.get("retrieval") or {}),
                "attempt_log": result.get("attempt_log", []),
            }
            rows.append(row)
            all_results.append(row)
            if on_progress:
                on_progress(
                    {
                        "done": done,
                        "total": total,
                        "case": case["label"],
                        "question": item["id"],
                        "phase": f"готово: {item['id']}",
                        "last": {
                            "id": item["id"],
                            "answer": answer[:300],
                            "fact_hit": row["fact_hit"],
                            "citation_ok": row["citation_ok"],
                            "refusal_ok": row["refusal_ok"],
                        },
                    }
                )
        if rows:
            summary = _case_summary(case, rows, time.time() - case_started)
            summaries.append(summary)
        if cancelled:
            break

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "preset": preset,
        "cases": [CASES[case_id] for case_id in case_ids],
        "summaries": summaries,
        "results": all_results,
        "recommendation": _recommend(summaries),
        "cancelled": cancelled,
        "duration_s": round(time.time() - started, 1),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "day29_bench.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(report)
    return report

