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

# Stop on archives whose parts would expand far beyond any real document (a zip bomb).
_MAX_PART_BYTES = 64 * 1024 * 1024
_HEADING_STYLE = re.compile(r"^(heading\s*\d*|title|subtitle)$", re.IGNORECASE)
_MAX_HEADING_CHARS = 200

OFFICE_SUFFIXES = frozenset({".docx", ".pptx", ".xlsx"})


def office_sections(path: Path) -> list[Section]:
    """The sections of a DOCX, PPTX or XLSX file; ValueError if it cannot be read."""
    suffix = path.suffix.lower()
    try:
        with zipfile.ZipFile(path) as archive:
            if suffix == ".docx":
                return _docx(archive)
            if suffix == ".pptx":
                return _pptx(archive)
            if suffix == ".xlsx":
                return _xlsx(archive)
    except (zipfile.BadZipFile, KeyError, ET.ParseError, OSError) as exc:
        raise ValueError(f"Cannot read {suffix[1:].upper()} {path.name!r}: {exc}") from exc
    raise ValueError(f"Unsupported Office file {path.name!r}")


def _xml(archive: zipfile.ZipFile, name: str) -> ET.Element:
    info = archive.getinfo(name)
    if info.file_size > _MAX_PART_BYTES:
        raise ValueError(f"part {name!r} expands to {info.file_size} bytes")
    return ET.fromstring(archive.read(info))


def _rels(archive: zipfile.ZipFile, part: str) -> dict[str, str]:
    """Relationship id -> archive path of the target, for one part."""
    folder, name = posixpath.split(part)
    rels_name = posixpath.join(folder, "_rels", name + ".rels")
    if rels_name not in archive.namelist():
        return {}
    out = {}
    for rel in _xml(archive, rels_name).iter(f"{_REL}Relationship"):
        target = rel.get("Target", "")
        if rel.get("TargetMode") == "External":
            continue
        path = target.lstrip("/") if target.startswith("/") else posixpath.join(folder, target)
        out[rel.get("Id", "")] = posixpath.normpath(path)
    return out


# --- DOCX ---


def _docx_paragraph_text(para: ET.Element) -> str:
    parts: list[str] = []
    for node in para.iter():
        if node.tag == f"{_W}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{_W}tab":
            parts.append("\t")
        elif node.tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
    return "".join(parts).strip()


def _docx_heading_styles(archive: zipfile.ZipFile) -> set[str]:
    """Style ids that are headings: named "heading N" / "Title", or with an outline level.

    Ids are localized (a Korean template may use "1" for Heading 1), so names decide.
    """
    if "word/styles.xml" not in archive.namelist():
        return set()
    ids = set()
    for style in _xml(archive, "word/styles.xml").iter(f"{_W}style"):
        name = style.find(f"{_W}name")
        outline = style.find(f"{_W}pPr/{_W}outlineLvl")
        if (name is not None and _HEADING_STYLE.match(name.get(f"{_W}val", ""))) or (
            outline is not None
        ):
            ids.add(style.get(f"{_W}styleId", ""))
    return ids


def _docx(archive: zipfile.ZipFile) -> list[Section]:
    headings = _docx_heading_styles(archive)
    body = _xml(archive, "word/document.xml").find(f"{_W}body")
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
        style = para.find(f"{_W}pPr/{_W}pStyle")
        is_heading = para.find(f"{_W}pPr/{_W}outlineLvl") is not None or (
            style is not None and style.get(f"{_W}val", "") in headings
        )
        if is_heading:
            flush()
            heading = " ".join(text.split())[:_MAX_HEADING_CHARS]
        lines.append(text)
    flush()
    return sections


# --- PPTX ---


def _pptx(archive: zipfile.ZipFile) -> list[Section]:
    """One section per slide, in presentation order (not file-name order)."""
    pres = "ppt/presentation.xml"
    rels = _rels(archive, pres)
    order = [
        rels[sid.get(f"{_R}id", "")]
        for sid in _xml(archive, pres).iter(f"{_P}sldId")
        if sid.get(f"{_R}id", "") in rels
    ]
    sections: list[Section] = []
    for number, part in enumerate(order, 1):
        paragraphs = []
        for para in _xml(archive, part).iter(f"{_A}p"):
            text = "".join(t.text or "" for t in para.iter(f"{_A}t")).strip()
            if text:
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


def _xlsx(archive: zipfile.ZipFile) -> list[Section]:
    """One section per sheet: each row is its cells' text joined by tabs."""
    shared: list[str] = []
    if "xl/sharedStrings.xml" in archive.namelist():
        for item in _xml(archive, "xl/sharedStrings.xml").iter(f"{_S}si"):
            shared.append("".join(t.text or "" for t in item.iter(f"{_S}t")))
    book = "xl/workbook.xml"
    rels = _rels(archive, book)
    sections: list[Section] = []
    for sheet in _xml(archive, book).iter(f"{_S}sheet"):
        part = rels.get(sheet.get(f"{_R}id", ""))
        if part is None:
            continue
        rows = []
        for row in _xml(archive, part).iter(f"{_S}row"):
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
                if text.strip():
                    cells[_cell_ref_column(cell.get("r", "")) or len(cells) + 1] = text.strip()
            if cells:
                rows.append("\t".join(cells[c] for c in sorted(cells)))
        if rows:
            sections.append(("\n".join(rows), {"sheet": sheet.get("name", "")}))
    return sections
