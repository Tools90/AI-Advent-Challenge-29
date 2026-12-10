from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from .chunking import Chunk


SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    strategy TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    section TEXT NOT NULL,
    content_type TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    reasons TEXT NOT NULL DEFAULT '[]',
    content TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def write_index(
    path: Path,
    chunks: list[Chunk],
    vectors: np.ndarray,
    meta: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    connection = sqlite3.connect(path)
    try:
        connection.executescript(SCHEMA)
        connection.executemany(
            """
            INSERT INTO chunks (
                chunk_id, strategy, source, title, section, content_type,
                chunk_index, char_start, char_end, char_count, token_count,
                reasons, content, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk.chunk_id,
                    chunk.strategy,
                    chunk.source,
                    chunk.title,
                    chunk.section,
                    chunk.content_type,
                    chunk.chunk_index,
                    chunk.start,
                    chunk.end,
                    chunk.char_count,
                    chunk.token_count,
                    json.dumps(chunk.reasons or [], ensure_ascii=False),
                    chunk.content,
                    vectors[index].astype(np.float32).tobytes(),
                )
                for index, chunk in enumerate(chunks)
            ],
        )
        connection.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [(key, json.dumps(value, ensure_ascii=False)) for key, value in meta.items()],
        )
        connection.commit()
    finally:
        connection.close()


def load_rows(path: Path) -> list[dict[str, object]]:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT chunk_id, strategy, source, title, section, content_type,
                   chunk_index, char_start, char_end, char_count, token_count,
                   reasons, content, embedding
            FROM chunks
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def read_meta(path: Path) -> dict[str, object]:
    connection = sqlite3.connect(path)
    try:
        rows = connection.execute("SELECT key, value FROM meta").fetchall()
        return {key: json.loads(value) for key, value in rows}
    finally:
        connection.close()
