from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import bench29, engine28
from .chat_store import store as chat_store
from .config import DEFAULT_MODEL, HOST, INDEX_PATH, OLLAMA_URL, PORT, REPORTS_DIR, ROOT, WEB_DIR
from .embeddings import load_model

app = FastAPI(title="AI Advent Day 29 — Local LLM Tuning", version="1.0")

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
logger = logging.getLogger("day29")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.FileHandler(LOG_DIR / "day29.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
logger.propagate = False

_bench_lock = threading.Lock()
_bench_state: dict[str, Any] = {
    "running": False,
    "cancel": False,
    "logs": "",
    "error": "",
    "current": 0,
    "total": 0,
    "phase": "",
    "last": {},
    "report": {},
}

_embedder = None
_embedder_lock = threading.Lock()


class ChatRequest(BaseModel):
    model: str = DEFAULT_MODEL
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=12)
    context_mode: str = "compressed"
    budget_tokens: int = Field(default=2600, ge=500, le=12000)
    num_ctx: int = Field(default=4096, ge=2048, le=32768)
    prompt_template: str = "detailed"


class ClientLog(BaseModel):
    stage: str = ""
    data: Any = None


@app.middleware("http")
async def request_logger(request: Request, call_next):
    started = time.perf_counter()
    logger.info("START %s %s", request.method, request.url.path)
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("FAIL %s %s", request.method, request.url.path)
        raise
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    logger.info("END %s %s status=%s ms=%s", request.method, request.url.path, response.status_code, elapsed)
    return response


def get_embedder():
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            _embedder = load_model()
        return _embedder


async def _models() -> list[dict[str, Any]]:
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(f"{OLLAMA_URL}/api/tags")
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"Ollama недоступна: {exc}") from exc
    result = []
    for item in data.get("models", []):
        details = item.get("details") or {}
        result.append(
            {
                "name": item.get("name") or item.get("model"),
                "size_gb": round(float(item.get("size") or 0) / 1024**3, 2),
                "parameters": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
            }
        )
    return result


def _bench_status_snapshot() -> dict[str, Any]:
    with _bench_lock:
        state = json.loads(json.dumps(_bench_state, ensure_ascii=False))
    if not state["report"]:
        path = REPORTS_DIR / "day29_bench.json"
        if path.exists():
            try:
                state["report"] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    return state


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(
        WEB_DIR / "index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.post("/api/clientlog")
async def clientlog(payload: ClientLog) -> dict[str, Any]:
    logger.info("CLIENT stage=%s data=%s", payload.stage, json.dumps(payload.data, ensure_ascii=False)[:2000])
    return {"status": "ok"}


@app.get("/api/status")
async def status() -> dict[str, Any]:
    models = await _models()
    names = {item["name"] for item in models}
    index_ok = INDEX_PATH.exists()
    return {
        "online": True,
        "models": models,
        "default_model": DEFAULT_MODEL,
        "index": {"path": str(INDEX_PATH), "exists": index_ok, "bytes": INDEX_PATH.stat().st_size if index_ok else 0},
        "cases": list(bench29.CASES.values()),
        "presets": bench29.PRESETS,
        "bench_items": bench29.item_count(),
        "question_limit": bench29.QUESTION_LIMIT,
        "missing_models": sorted({case["model"] for case in bench29.CASES.values()} - names),
    }


@app.get("/api/history")
async def history() -> dict[str, Any]:
    return {"messages": chat_store.load()}


@app.post("/api/chat")
async def chat(payload: ChatRequest) -> dict[str, Any]:
    logger.info(
        "CHAT start model=%s ctx=%s template=%s q_len=%s",
        payload.model,
        payload.num_ctx,
        payload.prompt_template,
        len(payload.question),
    )
    models = await _models()
    if payload.model not in {item["name"] for item in models}:
        raise HTTPException(status_code=400, detail=f"Модель «{payload.model}» не установлена в Ollama")
    try:
        result = await run_in_threadpool(
            engine28.ask,
            payload.question,
            embedder=get_embedder(),
            model=payload.model,
            index_path=INDEX_PATH,
            top_k=payload.top_k,
            context_mode=payload.context_mode,
            budget_tokens=payload.budget_tokens,
            num_ctx=payload.num_ctx,
            max_retries=0,
            prompt_template=payload.prompt_template,
            stream=False,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}") from exc
    logger.info(
        "CHAT done model=%s insufficient=%s citations=%s latency_ms=%s",
        payload.model,
        result.get("insufficient"),
        len(result.get("citations") or []),
        (result.get("llm") or {}).get("latency_ms"),
    )
    chat_store.append({"role": "user", "content": payload.question})
    chat_store.append(
        {
            "role": "assistant",
            "content": result.get("answer", ""),
            "model": payload.model,
            "result": result,
        }
    )
    return result


@app.post("/api/bench/start")
async def bench_start(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    preset = str((payload or {}).get("preset") or "full")
    if preset not in bench29.PRESETS:
        raise HTTPException(status_code=400, detail=f"Неизвестный пресет: {preset}")
    models = await _models()
    names = {item["name"] for item in models}
    needed = {bench29.CASES[case_id]["model"] for case_id in bench29.PRESETS[preset]}
    missing = sorted(needed - names)
    if missing:
        raise HTTPException(status_code=400, detail="Не установлены модели: " + ", ".join(missing))
    with _bench_lock:
        if _bench_state["running"]:
            raise HTTPException(status_code=409, detail="Бенчмарк уже идёт")
        _bench_state.update(
            {
                "running": True,
                "cancel": False,
                "logs": f"Запуск пресета {preset}.\n",
                "error": "",
                "current": 0,
                "total": len(bench29.PRESETS[preset]) * bench29.item_count(),
                "phase": "старт",
                "last": {},
                "report": {},
            }
        )

    def run() -> None:
        def progress(info: dict[str, Any]) -> None:
            with _bench_lock:
                _bench_state["current"] = int(info.get("done") or 0)
                _bench_state["total"] = int(info.get("total") or 0)
                _bench_state["phase"] = str(info.get("phase") or "")
                if info.get("last"):
                    _bench_state["last"] = info["last"]
                line = f"[{info.get('done')}/{info.get('total')}] {info.get('phase')}\n"
                _bench_state["logs"] = (_bench_state["logs"] + line)[-20000:]

        def should_stop() -> bool:
            with _bench_lock:
                return bool(_bench_state["cancel"])

        try:
            report = bench29.run_bench(get_embedder(), preset=preset, on_progress=progress, should_stop=should_stop)
            with _bench_lock:
                _bench_state["report"] = report
                _bench_state["phase"] = "остановлено" if report.get("cancelled") else "готово"
                _bench_state["logs"] = (_bench_state["logs"] + f"Готово. Длительность {report.get('duration_s')} с.\n")[-20000:]
        except Exception as exc:
            logger.exception("BENCH failed")
            with _bench_lock:
                _bench_state["error"] = f"{type(exc).__name__}: {exc}"
                _bench_state["logs"] = (_bench_state["logs"] + f"Ошибка: {exc}\n")[-20000:]
        finally:
            with _bench_lock:
                _bench_state["running"] = False

    threading.Thread(target=run, daemon=True).start()
    return {"started": True}


@app.post("/api/bench/stop")
async def bench_stop() -> dict[str, Any]:
    with _bench_lock:
        if not _bench_state["running"]:
            return {"stopped": False, "detail": "Бенчмарк не запущен"}
        _bench_state["cancel"] = True
        _bench_state["phase"] = "останавливаю после текущего запроса"
    return {"stopped": True}


@app.get("/api/bench/status")
async def bench_status() -> dict[str, Any]:
    return _bench_status_snapshot()


@app.post("/api/clear")
async def clear() -> dict[str, Any]:
    with _bench_lock:
        if _bench_state["running"]:
            raise HTTPException(status_code=409, detail="Нельзя очистить, пока идёт бенчмарк")
        _bench_state.update(
            {
                "running": False,
                "cancel": False,
                "logs": "",
                "error": "",
                "current": 0,
                "total": 0,
                "phase": "",
                "last": {},
                "report": {},
            }
        )
    chat_store.clear()
    for name in ("day29_bench.json", "day29_bench.md"):
        (REPORTS_DIR / name).unlink(missing_ok=True)
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)

