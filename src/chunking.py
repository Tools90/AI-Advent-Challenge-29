from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .ingest import Document, Section

FIXED_SIZE = 600
FIXED_OVERLAP = 80
STRUCTURAL_MAX = 1200


@dataclass
class Chunk:
    chunk_id: str
    strategy: str
    source: str
    title: str
    section: str
    content_type: str
    chunk_index: int
    start: int
    end: int
    content: str
    token_count: int = 0
    reasons: list[str] | None = None

    @property
    def char_count(self) -> int:
        return len(self.content)


def section_at(sections: list[Section], offset: int) -> str:
    for section in sections:
        if section.start <= offset < section.end:
            return section.title
    if sections:
        return sections[-1].title
    return "Документ"


def make_chunk_id(strategy: str, doc: Document, index: int) -> str:
    raw = f"{strategy}:{doc.source}:{index}".encode("utf-8")
    return f"{strategy}:{hashlib.sha1(raw).hexdigest()[:16]}"


def fixed_chunks(doc: Document, size: int = FIXED_SIZE, overlap: int = FIXED_OVERLAP) -> list[Chunk]:
    if not doc.text.strip():
        return []
    step = max(1, size - overlap)
    raw: list[Chunk] = []
    start = 0
    index = 0
    while start < len(doc.text):
        end = min(start + size, len(doc.text))
        content = doc.text[start:end]
        if content.strip():
            raw.append(
                Chunk(
                    chunk_id=make_chunk_id("fixed", doc, index),
                    strategy="fixed",
                    source=doc.source,
                    title=doc.title,
                    section=section_at(doc.sections, start),
                    content_type=doc.content_type,
                    chunk_index=index,
                    start=start,
                    end=end,
                    content=content,
                )
            )
            index += 1
        if end >= len(doc.text):
            break
        start += step

    if len(raw) > 1 and raw[-1].char_count < 120:
        tail = raw.pop()
        previous = raw[-1]
        previous.end = len(doc.text)
        previous.content = doc.text[previous.start : previous.end]
    return raw


def structural_chunks(doc: Document, max_chars: int = STRUCTURAL_MAX) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for section in doc.sections:
        raw = doc.text[section.start : section.end]
        if not raw.strip():
            continue
        pieces = split_long_text(raw, max_chars)
        prefix = context_prefix(doc, section, raw)
        for piece_start, piece_end in pieces:
            content = raw[piece_start:piece_end].strip()
            if not content:
                continue
            if not content.startswith(prefix.split("\n", 1)[0]):
                content = prefix + "\n\n" + content
            start = section.start + piece_start
            end = section.start + piece_end
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id("structural", doc, index),
                    strategy="structural",
                    source=doc.source,
                    title=doc.title,
                    section=section.title,
                    content_type=doc.content_type,
                    chunk_index=index,
                    start=start,
                    end=end,
                    content=content,
                )
            )
            index += 1
    return chunks


def context_prefix(doc: Document, section: Section, raw: str) -> str:
    if doc.content_type == "markdown":
        match = re.match(r"^(#{1,6})\s+.+$", raw.splitlines()[0] if raw.splitlines() else "")
        if match:
            return match.group(0).strip()
        return f"## {section.title}"
    if doc.content_type == "code":
        first = raw.splitlines()[0].strip() if raw.splitlines() else ""
        if re.match(r"^(?:func|type|def|class|function|const|let|var)\b", first):
            return first
        return f"// {section.title}"
    if section.title.startswith("PDF page"):
        return f"[{section.title}]"
    return f"[{section.title}]"


def split_long_text(text: str, max_chars: int) -> list[tuple[int, int]]:
    if len(text.strip()) <= max_chars:
        return [(0, len(text))]

    pieces: list[tuple[int, int]] = []
    start = 0
    length = len(text)
    while start < length:
        if length - start <= max_chars:
            end = length
        else:
            window_end = start + max_chars
            preferred = [
                text.rfind("\n\n", start + max_chars // 2, window_end),
                text.rfind("\n", start + max_chars // 2, window_end),
                text.rfind(". ", start + max_chars // 2, window_end),
                text.rfind(" ", start + max_chars // 2, window_end),
            ]
            end = next((value for value in preferred if value > start), window_end)
            if end <= start:
                end = window_end
        if text[start:end].strip():
            pieces.append((start, end))
        if end >= length:
            break
        start = end
        while start < length and text[start].isspace():
            start += 1
    return pieces
