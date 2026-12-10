from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk
from .ingest import Document


@dataclass
class Span:
    start: int
    end: int


def sentence_spans(text: str) -> list[Span]:
    spans: list[Span] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char in ".!?…":
            end = index + 1
            while end < length and text[end] in "\"')]}»”":
                end += 1
            if end >= length or text[end].isspace():
                spans.append(Span(start, end))
                start = end
                while start < length and text[start].isspace():
                    start += 1
                index = start
                continue
        if char == "\n" and _hard_line_boundary(text, index):
            if start < index:
                spans.append(Span(start, index))
            start = index + 1
            while start < length and text[start].isspace():
                start += 1
            index = start
            continue
        index += 1
    if start < length and text[start:].strip():
        spans.append(Span(start, length))
    return spans


def _hard_line_boundary(text: str, newline_index: int) -> bool:
    tail = text[newline_index:]
    if tail.startswith("\n\n"):
        return True
    return bool(re.match(r"\n(?:#{1,6}\s|\s*(?:[-*+]|\d+\.)\s|\s*\|)", tail))


def declaration_spans(text: str) -> list[Span]:
    matches = list(
        re.finditer(
            r"^(?:func|type|def|class|function|const|let|var)\b.*$",
            text,
            re.MULTILINE,
        )
    )
    spans: list[Span] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        spans.append(Span(match.start(), end))
    return spans


def line_spans(text: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    cursor = 0
    for line in text.splitlines(keepends=True):
        out.append((cursor, cursor + len(line), line.rstrip("\n")))
        cursor += len(line)
    return out


def table_spans(text: str) -> list[Span]:
    lines = line_spans(text)
    spans: list[Span] = []
    index = 0
    while index < len(lines):
        start, _, line = lines[index]
        if not line.strip().startswith("|") or not line.strip().endswith("|"):
            index += 1
            continue
        end_index = index
        while end_index + 1 < len(lines):
            next_line = lines[end_index + 1][2].strip()
            if next_line.startswith("|") and next_line.endswith("|"):
                end_index += 1
            else:
                break
        end = lines[end_index][1]
        spans.append(Span(start, end))
        index = end_index + 1
    return spans


def list_spans(text: str) -> list[Span]:
    lines = line_spans(text)
    spans: list[Span] = []
    index = 0
    while index < len(lines):
        if not re.match(r"^\s*(?:[-*+]|\d+\.)\s+", lines[index][2]):
            index += 1
            continue
        start = lines[index][0]
        end_index = index
        while end_index + 1 < len(lines) and re.match(
            r"^\s*(?:[-*+]|\d+\.)\s+", lines[end_index + 1][2]
        ):
            end_index += 1
        spans.append(Span(start, lines[end_index][1]))
        index = end_index + 1
    return spans


def is_inside(offset: int, spans: list[Span]) -> bool:
    return any(span.start < offset < span.end for span in spans)


def split_at_boundary(offset: int, spans: list[Span]) -> bool:
    return is_inside(offset, spans)


def chunk_assessment(
    chunk: Chunk,
    doc: Document,
    sentences: list[Span],
    functions: list[Span],
    tables: list[Span],
    lists: list[Span],
) -> dict[str, object]:
    reasons: list[str] = []
    if doc.content_type in {"markdown", "pdf"}:
        if split_at_boundary(chunk.start, sentences) or split_at_boundary(chunk.end, sentences):
            reasons.append("sentence_break")
        if doc.content_type == "markdown":
            if split_at_boundary(chunk.start, tables) or split_at_boundary(chunk.end, tables):
                reasons.append("table_break")
            if split_at_boundary(chunk.start, lists) or split_at_boundary(chunk.end, lists):
                reasons.append("list_break")
    if doc.content_type == "code":
        if split_at_boundary(chunk.start, functions) or split_at_boundary(chunk.end, functions):
            reasons.append("function_break")

    if doc.content_type == "code":
        if not re.search(r"(?m)^\s*(?:func|type|def|class|function|const|let|var)\b", chunk.content):
            reasons.append("no_signature")
    elif doc.content_type == "markdown":
        if not re.search(r"(?m)^#{1,6}\s+", chunk.content):
            reasons.append("no_heading")
        pipe_lines = [line for line in chunk.content.splitlines() if line.strip().startswith("|")]
        if len(pipe_lines) >= 2 and not any("---" in line for line in pipe_lines[:3]):
            reasons.append("table_without_header")
        first_line = next((line.strip() for line in chunk.content.splitlines() if line.strip()), "")
        if re.match(r"^(?:[-*+]|\d+\.)\s+", first_line) and is_inside(chunk.start, lists):
            reasons.append("list_without_intro")
    elif doc.content_type == "pdf":
        if "[PDF page" not in chunk.content:
            reasons.append("no_page_context")

    chunk.reasons = reasons
    return {
        "chunk_id": chunk.chunk_id,
        "source": chunk.source,
        "title": chunk.title,
        "section": chunk.section,
        "content_type": chunk.content_type,
        "chunk_index": chunk.chunk_index,
        "char_start": chunk.start,
        "char_end": chunk.end,
        "char_count": chunk.char_count,
        "token_count": chunk.token_count,
        "reasons": reasons,
        "preview": chunk.content[:420].replace("\r", ""),
    }


def analyze_strategy(
    chunks: list[Chunk],
    docs_by_source: dict[str, Document],
) -> dict[str, object]:
    cache: dict[str, tuple[list[Span], list[Span], list[Span], list[Span]]] = {}
    assessments = []
    for chunk in chunks:
        doc = docs_by_source[chunk.source]
        if chunk.source not in cache:
            cache[chunk.source] = (
                sentence_spans(doc.text),
                declaration_spans(doc.text) if doc.content_type == "code" else [],
                table_spans(doc.text) if doc.content_type == "markdown" else [],
                list_spans(doc.text) if doc.content_type == "markdown" else [],
            )
        sentences, functions, tables, lists = cache[chunk.source]
        assessments.append(chunk_assessment(chunk, doc, sentences, functions, tables, lists))

    char_sizes = [int(item["char_count"]) for item in assessments]
    token_sizes = [int(item["token_count"]) for item in assessments]

    def size_stats(values: list[int]) -> dict[str, float | int]:
        if not values:
            return {"min": 0, "median": 0, "mean": 0, "max": 0, "total": 0}
        return {
            "min": min(values),
            "median": statistics.median(values),
            "mean": round(statistics.mean(values), 1),
            "max": max(values),
            "total": sum(values),
        }

    break_names = {
        "sentence_break": "sentence",
        "function_break": "function",
        "table_break": "table",
        "list_break": "list",
    }
    breaks: dict[str, int] = {}
    for reason, label in break_names.items():
        breaks[label] = sum(1 for item in assessments if reason in item["reasons"])
    breaks["any"] = sum(
        1
        for item in assessments
        if any(reason in item["reasons"] for reason in break_names)
    )

    context_names = [
        "no_heading",
        "no_signature",
        "table_without_header",
        "list_without_intro",
        "no_page_context",
    ]
    contextless = {
        name: sum(1 for item in assessments if name in item["reasons"]) for name in context_names
    }
    contextless["total"] = sum(
        1 for item in assessments if any(name in item["reasons"] for name in context_names)
    )

    bad = [item for item in assessments if item["reasons"]]
    examples = sorted(
        bad,
        key=lambda item: (
            -sum(1 for reason in item["reasons"] if reason.endswith("_break")),
            -len(item["reasons"]),
            int(item["char_count"]),
        ),
    )[:3]

    return {
        "count": len(chunks),
        "chars": size_stats(char_sizes),
        "tokens": size_stats(token_sizes),
        "breaks": breaks,
        "contextless": contextless,
        "examples": examples,
    }


def write_comparison(
    results: dict[str, dict[str, object]],
    manifest: dict[str, object],
    reports_dir: Path,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "comparison.json").write_text(
        json.dumps({"manifest": manifest, "strategies": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fixed = results["fixed"]
    structural = results["structural"]
    fixed_breaks = fixed["breaks"]["any"]
    structural_breaks = structural["breaks"]["any"]
    fixed_context = fixed["contextless"]["total"]
    structural_context = structural["contextless"]["total"]
    lines = [
        "# Сравнение стратегий chunking",
        "",
        "## Коротко",
        "",
        "| Показатель | fixed | structural |",
        "|---|---:|---:|",
        f"| Чанков | {fixed['count']} | {structural['count']} |",
        f"| Чанков с разрывами | {fixed_breaks} | {structural_breaks} |",
        f"| Чанков без контекста | {fixed_context} | {structural_context} |",
        "",
        f"**Главное:** structural даёт на **{fixed_breaks - structural_breaks}** меньше "
        f"разрывов и на **{fixed_context - structural_context}** меньше чанков без контекста.",
        "",
        "## Как читать отчёт",
        "",
        "- **Разрыв** — граница чанка прошла внутри предложения, функции, таблицы или списка.",
        "- **Без контекста** — в чанке нет заголовка, сигнатуры функции, шапки таблицы или контекста страницы PDF.",
        "- **fixed** — фиксированный размер, простая нарезка.",
        "- **structural** — нарезка по заголовкам, функциям и страницам.",
        "",
        "## Корпус",
        "",
        f"- Документов: **{manifest['document_count']}**",
        f"- Символов: **{manifest['total_chars']:,}**",
        f"- Оценка страниц: **{manifest['estimated_pages']:.1f}**",
        f"- PDF-страниц: **{manifest['pdf_pages']}**",
        "",
        "## Размеры чанков",
        "",
        "| Стратегия | Чанков | Символы: min / медиана / среднее / max | Токены: медиана / max |",
        "|---|---:|---|---:|",
    ]
    for name, data in (("fixed", fixed), ("structural", structural)):
        chars = data["chars"]
        tokens = data["tokens"]
        lines.append(
            f"| {name} | {data['count']} | "
            f"{chars['min']} / {chars['median']} / {chars['mean']} / {chars['max']} | "
            f"{tokens['median']} / {tokens['max']} |"
        )

    lines.extend(
        [
            "",
            "## Разрывы",
            "",
            "| Стратегия | Предложения | Функции | Таблицы | Списки | Любой разрыв |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, data in (("fixed", fixed), ("structural", structural)):
        breaks = data["breaks"]
        lines.append(
            f"| {name} | {breaks['sentence']} | {breaks['function']} | "
            f"{breaks['table']} | {breaks['list']} | {breaks['any']} |"
        )

    lines.extend(
        [
            "",
            "## Чанки без контекста",
            "",
            "| Стратегия | Нет заголовка/страницы | Нет сигнатуры кода | Таблица без шапки | Список без вступления | Всего |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, data in (("fixed", fixed), ("structural", structural)):
        ctx = data["contextless"]
        lines.append(
            f"| {name} | {ctx['no_heading'] + ctx['no_page_context']} | {ctx['no_signature']} | "
            f"{ctx['table_without_header']} | {ctx['list_without_intro']} | {ctx['total']} |"
        )

    lines.extend(["", "## Примеры проблемных чанков", ""])
    for name, data in (("fixed", fixed), ("structural", structural)):
        lines.append(f"### {name}")
        lines.append("")
        for example in data["examples"]:
            reasons = ", ".join(example["reasons"])
            lines.append(
                f"- `{example['chunk_id']}` · {example['source']} · "
                f"раздел: {example['section']} · {example['char_count']} символов"
            )
            lines.append(f"  - Причины: **{reasons}**")
            preview = example["preview"].strip().replace("```", "'''")
            lines.append("")
            lines.append("```text")
            lines.append(preview)
            lines.append("```")
            lines.append("")
        if not data["examples"]:
            lines.append("Проблемных чанков не найдено.")
            lines.append("")

    lines.extend(
        [
            "## Вывод",
            "",
            "- Fixed-size даёт предсказуемый размер, но чаще рвёт предложения, таблицы, списки и функции.",
            "- Structural сохраняет заголовки и сигнатуры, поэтому меньше теряет контекст.",
            "- Обе версии индекса сохранены отдельно и доступны для поиска.",
            "",
        ]
    )
    (reports_dir / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
