from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

TEXT_EXTENSIONS = {".md", ".markdown", ".txt"}
CODE_EXTENSIONS = {".go", ".py", ".js", ".ts", ".java", ".cs", ".rs", ".cpp", ".c", ".h"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | CODE_EXTENSIONS | {".pdf"}

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
GO_DECL_RE = re.compile(r"^(?:func|type)\b.*$", re.MULTILINE)
PY_DECL_RE = re.compile(r"^(?:async\s+def|def|class)\b.*$", re.MULTILINE)
JS_DECL_RE = re.compile(
    r"^(?:export\s+)?(?:async\s+)?(?:function|class)\b.*$|^(?:export\s+)?(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\(.*",
    re.MULTILINE,
)


@dataclass
class Section:
    title: str
    start: int
    end: int
    level: int = 0


@dataclass
class Document:
    doc_id: str
    source: str
    title: str
    content_type: str
    text: str
    sections: list[Section] = field(default_factory=list)
    pdf_pages: int = 0
    sha256: str = ""

    @property
    def char_count(self) -> int:
        return len(self.text)


def load_corpus(root: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            doc = read_pdf(path, root)
        else:
            text = read_text(path)
            relative = path.relative_to(root).as_posix()
            content_type = "code" if suffix in CODE_EXTENSIONS else "markdown"
            if content_type == "code":
                sections, title = code_sections(text, path.stem)
            else:
                sections, title = markdown_sections(text, path.stem)
            doc = Document(
                doc_id=hashlib.sha1(relative.encode("utf-8")).hexdigest()[:12],
                source=relative,
                title=title,
                content_type=content_type,
                text=text,
                sections=sections,
                sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
        docs.append(doc)
    return docs


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def markdown_sections(text: str, fallback_title: str) -> tuple[list[Section], str]:
    matches = list(HEADING_RE.finditer(text))
    title = fallback_title
    sections: list[Section] = []
    if matches:
        title = matches[0].group(2).strip() or fallback_title
        if matches[0].start() > 0 and text[: matches[0].start()].strip():
            sections.append(Section("Введение", 0, matches[0].start(), 0))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            sections.append(
                Section(
                    title=match.group(2).strip(),
                    start=match.start(),
                    end=end,
                    level=len(match.group(1)),
                )
            )
    else:
        sections.append(Section("Документ", 0, len(text), 0))
    return sections, title


def code_sections(text: str, fallback_title: str) -> tuple[list[Section], str]:
    if fallback_title.endswith(".go") or not fallback_title:
        title = fallback_title or "code"
    else:
        title = fallback_title
    declarations: list[tuple[int, str]] = []
    for match in GO_DECL_RE.finditer(text):
        declarations.append((match.start(), match.group(0).strip()))
    for match in PY_DECL_RE.finditer(text):
        declarations.append((match.start(), match.group(0).strip()))
    for match in JS_DECL_RE.finditer(text):
        declarations.append((match.start(), match.group(0).strip()))

    seen: set[int] = set()
    unique = []
    for start, line in sorted(declarations):
        if start not in seen:
            seen.add(start)
            unique.append((start, line))

    sections: list[Section] = []
    if not unique:
        return [Section("Файл", 0, len(text), 0)], title

    first = unique[0][0]
    if text[:first].strip():
        sections.append(Section("Заголовок файла", 0, first, 0))
    for index, (start, line) in enumerate(unique):
        end = unique[index + 1][0] if index + 1 < len(unique) else len(text)
        short = line[:90] + ("…" if len(line) > 90 else "")
        sections.append(Section(short, start, end, 0))
    return sections, title


def read_pdf(path: Path, root: Path) -> Document:
    relative = path.relative_to(root).as_posix()
    document = pymupdf.open(path)
    title = (document.metadata or {}).get("title") or path.stem
    parts: list[str] = []
    sections: list[Section] = []
    cursor = 0
    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            continue
        if parts:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(f"[PDF page {page_number}]\n")
        cursor += len(parts[-1])
        parts.append(text)
        cursor += len(text)
        sections.append(Section(f"PDF page {page_number}", start, cursor, 0))
    document.close()
    full_text = "".join(parts)
    return Document(
        doc_id=hashlib.sha1(relative.encode("utf-8")).hexdigest()[:12],
        source=relative,
        title=title.strip() or path.stem,
        content_type="pdf",
        text=full_text,
        sections=sections,
        pdf_pages=len([section for section in sections if section.title.startswith("PDF page")]),
        sha256=hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
    )
