from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .chunking import fixed_chunks, structural_chunks
from .embeddings import MODEL_NAME, count_tokens, embed_chunks, load_model
from .index_store import write_index
from .ingest import load_corpus
from .query import search

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
QUERIES = [
    "Как оркестратор маршрутизирует вызовы между MCP-серверами?",
    "Почему агент не должен выдумывать результат при ошибке инструмента?",
    "Как рассчитывается бюджет поездки?",
    "Что такое retrieval-augmented generation?",
]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    docs = load_corpus(CORPUS_DIR)
    if not docs:
        raise SystemExit("Корпус пуст: добавьте файлы в corpus/")

    docs_by_source = {doc.source: doc for doc in docs}
    total_chars = sum(doc.char_count for doc in docs)
    pdf_pages = sum(doc.pdf_pages for doc in docs)
    estimated_pages = round(total_chars / 1800, 1)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "corpus_dir": "corpus",
        "document_count": len(docs),
        "total_chars": total_chars,
        "estimated_pages": estimated_pages,
        "pdf_pages": pdf_pages,
        "model": MODEL_NAME,
        "documents": [
            {
                "source": doc.source,
                "title": doc.title,
                "content_type": doc.content_type,
                "chars": doc.char_count,
                "pdf_pages": doc.pdf_pages,
                "sha256": doc.sha256,
            }
            for doc in docs
        ],
    }

    fixed = [chunk for doc in docs for chunk in fixed_chunks(doc)]
    structural = [chunk for doc in docs for chunk in structural_chunks(doc)]

    print(f"Документов: {len(docs)}, символов: {total_chars:,}, страниц ~{estimated_pages}")
    print(f"Чанков fixed: {len(fixed)}, structural: {len(structural)}")

    model = load_model()
    count_tokens(model, fixed)
    count_tokens(model, structural)
    fixed_vectors = embed_chunks(model, fixed)
    structural_vectors = embed_chunks(model, structural)

    base_meta = {
        "model": MODEL_NAME,
        "dimension": int(structural_vectors.shape[1]) if len(structural) else 0,
        "created_at": manifest["created_at"],
    }
    write_index(
        DATA_DIR / "index_fixed.sqlite",
        fixed,
        fixed_vectors,
        {**base_meta, "strategy": "fixed", "chunk_count": len(fixed)},
    )
    write_index(
        DATA_DIR / "index_structural.sqlite",
        structural,
        structural_vectors,
        {**base_meta, "strategy": "structural", "chunk_count": len(structural)},
    )
    manifest["strategies"] = {
        "fixed": {"chunk_count": len(fixed)},
        "structural": {"chunk_count": len(structural)},
    }
    (DATA_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Готово: data/index_fixed.sqlite, data/index_structural.sqlite, data/manifest.json")


def write_query_demo(model) -> None:
    lines = [
        "# Проверка retrieval",
        "",
        "Один и тот же запрос к двум индексам. Показаны топ-3 результата.",
        "",
    ]
    for query in QUERIES:
        lines.extend([f"## {query}", ""])
        for strategy in ("fixed", "structural"):
            lines.append(f"### {strategy}")
            lines.append("")
            index_path = DATA_DIR / f"index_{strategy}.sqlite"
            for result in search(index_path, model, query, top_k=3):
                lines.append(
                    f"- `{result['score']:.3f}` · {result['source']} · {result['section']}"
                )
                lines.append(f"  - {result['preview']}")
            lines.append("")
    (REPORTS_DIR / "query_demo.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
