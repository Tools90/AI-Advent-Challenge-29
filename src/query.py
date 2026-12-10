from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .embeddings import load_model
from .index_store import load_rows


def search(index_path: Path, model, query: str, top_k: int = 5) -> list[dict[str, object]]:
    rows = load_rows(index_path)
    if not rows:
        return []
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0].astype(np.float32)
    scored = []
    for row in rows:
        vector = np.frombuffer(row["embedding"], dtype=np.float32)
        score = float(np.dot(query_vector, vector))
        scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    results = []
    for score, row in scored[:top_k]:
        results.append(
            {
                "score": round(score, 4),
                "chunk_id": row["chunk_id"],
                "source": row["source"],
                "section": row["section"],
                "content_type": row["content_type"],
                "preview": str(row["content"])[:300].replace("\n", " "),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Поиск по локальному индексу Day 21")
    parser.add_argument("query", help="поисковый запрос")
    parser.add_argument(
        "--index",
        choices=["fixed", "structural"],
        default="structural",
        help="какой индекс использовать",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    index_path = root / "data" / f"index_{args.index}.sqlite"
    if not index_path.exists():
        raise SystemExit(f"Индекс не найден: {index_path}. Сначала запустите python -m src.pipeline")
    model = load_model()
    for result in search(index_path, model, args.query, args.top_k):
        print(f"[{result['score']:.3f}] {result['source']} · {result['section']}")
        print(f"  {result['preview']}")
        print()


if __name__ == "__main__":
    main()
