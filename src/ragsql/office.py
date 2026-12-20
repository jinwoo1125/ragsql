"""Text from Office Open XML files (DOCX, PPTX, XLSX) with the standard library only (#83).

All three formats are zip archives of XML parts. Reading them with `zipfile` and
`xml.etree.ElementTree` keeps the core install dependency-free and handles any Unicode text
(Korean included), since the XML is UTF-8 by specification.

Each reader returns sections: (text, metadata) pairs in document order. DOCX yields one
section per heading (metadata `heading`), PPTX one per slide (`slide`), XLSX one per sheet
(`sheet`). The chunker splits sections further and copies their metadata to each chunk.
"""

from __future__ import annotations

import posixpath
import re
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from ragsql.ast import ScalarValue

Section = tuple[str, dict[str, ScalarValue]]

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"

# Stop on archives whose parts expand far beyond any real document (zip/text bombs).
_MAX_PART_BYTES = 64 * 1024 * 1024
_MAX_TOTAL_BYTES = 128 * 1024 * 1024
_MAX_TEXT_CHARS = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_HEADING_STYLE = re.compile(r"^(heading\s*\d*|title|subtitle)$", re.IGNORECASE)
_HEADING_OUTLINE_LEVELS = frozenset(str(i) for i in range(9))  # 9 is body text (ECMA-376)
_MAX_HEADING_CHARS = 200

OFFICE_SUFFIXES = frozenset({".docx", ".pptx", ".xlsx"})


@dataclass
class _OfficeBudget:
    total_bytes: int = 0
    total_chars: int = 0

    def add_chars(self, count: int) -> None:
        self.total_chars += count
        if self.total_chars > _MAX_TEXT_CHARS:
            raise ValueError(f"extracted text exceeds {_MAX_TEXT_CHARS} characters")


def office_sections(path: Path) -> list[Section]:
    """The sections of a DOCX, PPTX or XLSX file; ValueError if it cannot be read."""
    suffix = path.suffix.lower()
    budget = _OfficeBudget()
    try:
        with zipfile.ZipFile(path) as archive:
            if suffix == ".docx":
                return _docx(archive, budget)
            if suffix == ".pptx":
                return _pptx(archive, budget)
            if suffix == ".xlsx":
                return _xlsx(archive, budget)
    except (
        zipfile.BadZipFile,
        KeyError,
        ET.ParseError,
        OSError,
        zlib.error,
        EOFError,
        NotImplementedError,
        RuntimeError,
        RecursionError,
    ) as exc:
        raise ValueError(f"Cannot read {suffix[1:].upper()} {path.name!r}: {exc}") from exc
    raise ValueError(f"Unsupported Office file {path.name!r}")


def _xml(archive: zipfile.ZipFile, name: str, budget: _OfficeBudget) -> ET.Element:
    info = archive.getinfo(name)
    chunks: list[bytes] = []
    part_bytes = 0
    with archive.open(info) as stream:
        while True:
            chunk = stream.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            part_bytes += len(chunk)
            budget.total_bytes += len(chunk)
            if part_bytes > _MAX_PART_BYTES:
                raise ValueError(f"part {name!r} expands to more than {_MAX_PART_BYTES} bytes")
            if budget.total_bytes > _MAX_TOTAL_BYTES:
                raise ValueError(f"archive expands beyond {_MAX_TOTAL_BYTES} bytes")
            chunks.append(chunk)
    return ET.fromstring(b"".join(chunks))


def _rels(archive: zipfile.ZipFile, part: str, budget: _OfficeBudget) -> dict[str, str]:
    """Relationship id -> archive path of the target, for one part."""
    folder, name = posixpath.split(part)
    rels_name = posixpath.join(folder, "_rels", name + ".rels")
    if rels_name not in archive.namelist():
        return {}
    out = {}
    for rel in _xml(archive, rels_name, budget).iter(f"{_REL}Relationship"):
        target = rel.get("Target", "")
        if rel.get("TargetMode") == "External":
            continue
        path = target.lstrip("/") if target.startswith("/") else posixpath.join(folder, target)
        out[rel.get("Id", "")] = posixpath.normpath(path)
    return out


# --- DOCX ---


def _strip_mc_fallbacks(root: ET.Element) -> None:
    """Remove `<mc:Fallback>` elements so `<mc:AlternateContent>` is read once."""
    for parent in root.iter():
        fallbacks = [child for child in list(parent) if child.tag == f"{_MC}Fallback"]
        for fb in fallbacks:
            parent.remove(fb)


def _docx_paragraph_text(para: ET.Element) -> str:
    """Extract paragraph text without descending into nested `<w:txbxContent>` paragraphs."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        if node.tag == f"{_W}txbxContent":
            return
        if node.tag == f"{_W}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{_W}tab":
            parts.append("\t")
        elif node.tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
        for child in node:
            walk(child)

    walk(para)
    return "".join(parts).strip()


def _is_heading_outline(node: ET.Element | None) -> bool:
    if node is None:
        return False
    return node.get(f"{_W}val", "") in _HEADING_OUTLINE_LEVELS


def _docx_heading_styles(archive: zipfile.ZipFile, budget: _OfficeBudget) -> set[str]:
    """Style ids that are headings: named "heading N" / "Title", or with outline level 0-8.

    Ids are localized (a Korean template may use "1" for Heading 1), so names decide.
    """
    if "word/styles.xml" not in archive.namelist():
        return set()
    ids = set()
    for style in _xml(archive, "word/styles.xml", budget).iter(f"{_W}style"):
        name = style.find(f"{_W}name")
        outline = style.find(f"{_W}pPr/{_W}outlineLvl")
        style_id = style.get(f"{_W}styleId", "")
        if style_id and (
            (name is not None and _HEADING_STYLE.match(name.get(f"{_W}val", "")))
            or _is_heading_outline(outline)
        ):
            ids.add(style_id)
    return ids


def _docx(archive: zipfile.ZipFile, budget: _OfficeBudget) -> list[Section]:
    headings = _docx_heading_styles(archive, budget)
    body = _xml(archive, "word/document.xml", budget).find(f"{_W}body")
    if body is not None:
        _strip_mc_fallbacks(body)
    sections: list[Section] = []
    heading: str | None = None
    lines: list[str] = []

    def flush() -> None:
        text = "\n\n".join(lines).strip()
        if text:
            sections.append((text, {"heading": heading} if heading else {}))
        lines.clear()

    for para in body.iter(f"{_W}p") if body is not None else ():
        text = _docx_paragraph_text(para)
        if not text:
            continue
        budget.add_chars(len(text))
        style = para.find(f"{_W}pPr/{_W}pStyle")
        is_heading = _is_heading_outline(para.find(f"{_W}pPr/{_W}outlineLvl")) or (
            style is not None and style.get(f"{_W}val", "") in headings
        )
        if is_heading:
            flush()
            heading = " ".join(text.split())[:_MAX_HEADING_CHARS]
        lines.append(text)
    flush()
    return sections


# --- PPTX ---


def _pptx(archive: zipfile.ZipFile, budget: _OfficeBudget) -> list[Section]:
    """One section per slide, in presentation order (not file-name order)."""
    pres = "ppt/presentation.xml"
    rels = _rels(archive, pres, budget)
    order = [
        rels[sid.get(f"{_R}id", "")]
        for sid in _xml(archive, pres, budget).iter(f"{_P}sldId")
        if sid.get(f"{_R}id", "") in rels
    ]
    sections: list[Section] = []
    seen_parts: set[str] = set()
    for number, part in enumerate(order, 1):
        if part in seen_parts:
            continue
        seen_parts.add(part)
        paragraphs = []
        for para in _xml(archive, part, budget).iter(f"{_A}p"):
            text = "".join(t.text or "" for t in para.iter(f"{_A}t")).strip()
            if text:
                budget.add_chars(len(text))
                paragraphs.append(text)
        if paragraphs:
            sections.append(("\n".join(paragraphs), {"slide": number}))
    return sections


# --- XLSX ---


def _cell_ref_column(ref: str) -> int:
    col = 0
    for ch in ref:
        if not ch.isalpha():
            break
        col = col * 26 + (ord(ch.upper()) - ord("A") + 1)
    return col


def _xlsx(archive: zipfile.ZipFile, budget: _OfficeBudget) -> list[Section]:
    """One section per sheet: each row is its cells' text joined by tabs."""
    shared: list[str] = []
    if "xl/sharedStrings.xml" in archive.namelist():
        for item in _xml(archive, "xl/sharedStrings.xml", budget).iter(f"{_S}si"):
            shared.append("".join(t.text or "" for t in item.iter(f"{_S}t")))
    book = "xl/workbook.xml"
    rels = _rels(archive, book, budget)
    sections: list[Section] = []
    seen_parts: set[str] = set()
    for sheet in _xml(archive, book, budget).iter(f"{_S}sheet"):
        part = rels.get(sheet.get(f"{_R}id", ""))
        if part is None or part in seen_parts:
            continue
        seen_parts.add(part)
        rows = []
        for row in _xml(archive, part, budget).iter(f"{_S}row"):
            cells: dict[int, str] = {}
            for cell in row.iter(f"{_S}c"):
                kind = cell.get("t")
                value = cell.find(f"{_S}v")
                if kind == "inlineStr":
                    text = "".join(t.text or "" for t in cell.iter(f"{_S}t"))
                elif value is None or value.text is None:
                    continue
                elif kind == "s":
                    index = int(value.text)
                    text = shared[index] if 0 <= index < len(shared) else ""
                else:
                    text = value.text
                stripped = text.strip()
                if stripped:
                    budget.add_chars(len(stripped))
                    cells[_cell_ref_column(cell.get("r", "")) or len(cells) + 1] = stripped
            if cells:
                rows.append("\t".join(cells[c] for c in sorted(cells)))
        if rows:
            sections.append(("\n".join(rows), {"sheet": sheet.get("name", "")}))
    return sections
