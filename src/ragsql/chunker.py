"""Document loaders (text, Markdown, HTML, JSONL, PDF, Office, source code) and chunkers."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from ragsql.ast import ScalarValue
from ragsql.ignore import IgnoreRules
from ragsql.office import OFFICE_SUFFIXES, office_sections


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    source: str
    content: str
    index: int
    # What the loader knows about where the chunk came from (#83): page (PDF), slide (PPTX),
    # heading (DOCX), sheet (XLSX), language and symbol (code). WITH METADATA overrides it.
    metadata: Mapping[str, ScalarValue] = field(default_factory=dict)


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks, preferring natural whitespace boundaries."""
    return [piece for _, piece in chunk_spans(text, size=size, overlap=overlap)]


def chunk_spans(text: str, size: int = 500, overlap: int = 50) -> list[tuple[int, str]]:
    """`chunk_text`, with the offset in `text` where each chunk starts."""
    if size <= 0:
        raise ValueError(f"size must be > 0, got {size}")
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must satisfy 0 <= overlap < size, got {overlap}")

    cleaned = text.strip()
    if not cleaned:
        return []
    lead = len(text) - len(text.lstrip())
    if len(cleaned) <= size:
        return [(lead, cleaned)]

    chunks: list[tuple[int, str]] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(start + size, length)
        if end < length:
            # Prefer breaking on paragraph or whitespace in the second half of the window,
            # while always advancing past `overlap` so soft breaks never cause 1-char slides.
            min_break = start + max(size // 2, overlap + 1, 1)
            cut = cleaned.rfind("\n\n", min_break, end) if min_break < end else -1
            if cut == -1 and min_break < end:
                cut = cleaned.rfind("\n", min_break, end)
            if cut == -1 and min_break < end:
                cut = cleaned.rfind(" ", min_break, end)
            if cut > start:
                end = cut

        raw = cleaned[start:end]
        piece = raw.strip()
        if piece:
            chunks.append((lead + start + len(raw) - len(raw.lstrip()), piece))

        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        start = next_start
    return chunks


CODE_SUFFIXES = frozenset(
    (
        ".py .js .jsx .ts .tsx .go .rs .java .kt .c .h .cc .cpp .hpp .cs .rb .php .swift .scala .sh"
    ).split()
)


def _top_level_blocks(text: str) -> list[str]:
    """Split source code where a blank line is followed by an unindented line.

    That boundary starts a new top-level definition in most languages (def/class/func/...),
    keeping decorators and doc comments with what follows them.
    """
    blocks: list[list[str]] = [[]]
    prev_blank = False
    for line in text.splitlines():
        if prev_blank and line[:1] not in ("", " ", "\t") and blocks[-1]:
            blocks.append([])
        blocks[-1].append(line)
        prev_blank = not line.strip()
    return [b for b in ("\n".join(lines).strip() for lines in blocks) if b]


LANGUAGES: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".scala": "scala",
    ".sh": "shell",
}

_JVM_MODIFIERS = (
    r"(?:(?:public|private|protected|internal|static|final|abstract|override|open|suspend|"
    r"synchronized|async|virtual|sealed|data|inline|partial|default)\s+)"
)
_JS_DEFS = (
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?\s+([A-Za-z_$][\w$]*)"
    r"|class\s+([A-Za-z_$][\w$]*)"
    r"|(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?"
    r"(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]*)?=>)",
    r"^\s+(?:(?:static|async|get|set|public|private|protected|readonly)\s+)*"
    r"([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*(?::[^{]*)?\{\s*$",
)
# Lines that start a definition, per language: the first non-empty group is its name.
_DEFINITIONS: dict[str, tuple[str, ...]] = {
    "python": (r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_]\w*)",),
    "javascript": _JS_DEFS,
    "typescript": (
        *_JS_DEFS,
        r"^\s*(?:export\s+)?(?:declare\s+)?(?:interface|enum|type|namespace)\s+([A-Za-z_$][\w$]*)",
    ),
    "go": (r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)", r"^type\s+([A-Za-z_]\w*)"),
    "rust": (
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const|extern)\s+)*"
        r"(?:fn|struct|enum|trait|mod|union|impl(?:<[^>]*>)?)\s+([A-Za-z_]\w*)",
    ),
    "java": (
        rf"^\s*{_JVM_MODIFIERS}*(?:class|interface|enum|record|@interface)\s+([A-Za-z_]\w*)",
        rf"^\s*{_JVM_MODIFIERS}+(?:<[^>]*>\s*)?[\w<>\[\],.? ]+?\s+([A-Za-z_]\w*)\s*\([^;]*$",
    ),
    "kotlin": (
        rf"^\s*{_JVM_MODIFIERS}*(?:class|interface|object|fun|enum\s+class)\s+"
        r"(?:<[^>]*>\s*)?(?:[\w.]+\.)?([A-Za-z_]\w*)",
    ),
    "scala": (rf"^\s*{_JVM_MODIFIERS}*(?:class|trait|object|def)\s+([A-Za-z_]\w*)",),
    "csharp": (
        rf"^\s*{_JVM_MODIFIERS}*(?:class|interface|struct|enum|record|namespace)\s+([A-Za-z_][\w.]*)",
        rf"^\s*{_JVM_MODIFIERS}+[\w<>\[\],.? ]+?\s+([A-Za-z_]\w*)\s*\([^;]*$",
    ),
    "swift": (
        r"^\s*(?:(?:public|private|internal|fileprivate|open|static|final|override|mutating)\s+)*"
        r"(?:func|class|struct|enum|protocol|extension|actor)\s+([A-Za-z_]\w*)",
    ),
    "ruby": (r"^\s*(?:def|class|module)\s+(?:self\.)?([A-Za-z_][\w?!]*)",),
    "php": (
        r"^\s*(?:(?:public|private|protected|static|abstract|final)\s+)*"
        r"(?:function|class|interface|trait|enum)\s+&?([A-Za-z_]\w*)",
    ),
    "c": (r"^(?:[A-Za-z_][\w\*]*[\s\*]+)+\**([A-Za-z_]\w*)\s*\([^;]*$",),
    "cpp": (
        r"^\s*(?:template\s*<[^>]*>\s*)?(?:class|struct|namespace)\s+([A-Za-z_]\w*)",
        r"^(?:[A-Za-z_][\w\*&:<>,]*[\s\*&]+)+[\*&]*([A-Za-z_~][\w:~]*)\s*\([^;]*$",
    ),
    "shell": (r"^\s*(?:function\s+([A-Za-z_][\w-]*)|([A-Za-z_][\w-]*)\s*\(\)\s*\{)",),
}
_COMPILED_DEFINITIONS = {
    lang: tuple(re.compile(p) for p in patterns) for lang, patterns in _DEFINITIONS.items()
}
_NOT_NAMES = frozenset("if for while switch catch return else new sizeof do try with".split())
_LEADING = ("@", "#", "//", "/*", "*", "--")  # decorators and comments stay with what follows


_MAX_DEFINITION_LINE = 400  # longer lines are never treated as definitions (bounds regex cost)


def _definition_name(line: str, language: str | None) -> str | None:
    if len(line) > _MAX_DEFINITION_LINE:
        return None
    for pattern in _COMPILED_DEFINITIONS.get(language or "", ()):
        match = pattern.match(line)
        if match:
            name = next((g for g in match.groups() if g), None)
            if name and name not in _NOT_NAMES:
                return name
    return None


def _split_block(block: str, size: int, overlap: int, language: str | None) -> list[str]:
    """Split an oversized block at nested definitions, packing them into `size` chunks.

    Only blocks longer than `size` reach here. A piece that is still too long, or a block
    without a recognized definition inside, falls back to `chunk_text`.
    """
    lines = block.split("\n")
    starts = [0]
    for i in range(1, len(lines)):
        if _definition_name(lines[i], language) is None:
            continue
        start = i
        while start - 1 > starts[-1] and lines[start - 1].strip().startswith(_LEADING):
            start -= 1
        starts.append(start)
    if len(starts) == 1:
        return chunk_text(block, size=size, overlap=overlap)
    segments = [
        "\n".join(lines[a:b]).strip("\n")
        for a, b in zip(starts, [*starts[1:], len(lines)], strict=True)
    ]
    chunks: list[str] = []
    buf = ""
    for segment in segments:
        if not segment.strip():
            continue
        if len(segment) > size:
            if buf.strip():
                chunks.append(buf.strip())
            buf = ""
            chunks.extend(chunk_text(segment, size=size, overlap=overlap))
        elif not buf:
            buf = segment
        elif len(buf) + 1 + len(segment) <= size:
            buf = f"{buf}\n{segment}"
        else:
            chunks.append(buf.strip())
            buf = segment
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def chunk_code(
    text: str, size: int = 500, overlap: int = 50, *, language: str | None = None
) -> list[str]:
    """Pack whole top-level blocks into chunks of at most `size` characters.

    A block longer than `size` is split at its nested definitions (methods of a class, for
    example) when `language` is known, and falls back to `chunk_text` (with `overlap`)
    otherwise or when a piece is still too long.
    """
    chunks: list[str] = []
    buf = ""
    for block in _top_level_blocks(text):
        if len(block) > size:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.extend(_split_block(block, size, overlap, language))
        elif not buf:
            buf = block
        elif len(buf) + 2 + len(block) <= size:
            buf = f"{buf}\n\n{block}"
        else:
            chunks.append(buf)
            buf = block
    if buf:
        chunks.append(buf)
    return chunks


def code_symbols(chunks: list[str], language: str | None) -> list[str | None]:
    """Per chunk, the first definition it contains, else the one it continues."""
    out: list[str | None] = []
    current: str | None = None
    for chunk in chunks:
        names = [n for n in (_definition_name(line, language) for line in chunk.split("\n")) if n]
        out.append(names[0] if names else current)
        if names:
            current = names[-1]
    return out


def code_paths(text: str, chunks: list[str], language: str | None) -> list[tuple[str, ...]]:
    """Per chunk, the enclosing definitions (outermost first) of its first definition line,
    or of its first line when it has none, found by indentation."""
    lines = text.split("\n")
    # The definition stack in effect at each line.
    stacks: list[tuple[str, ...]] = []
    stack: list[tuple[int, str]] = []
    for line in lines:
        stripped = line.strip()
        if stripped:
            indent = len(line) - len(line.lstrip())
            name = _definition_name(line, language)
            closes = stripped[0] in "})]" or stripped.startswith("end")
            while stack and (
                indent < stack[-1][0] or (indent == stack[-1][0] and (name or not closes))
            ):
                stack.pop()
            if name:
                stack.append((indent, name))
        stacks.append(tuple(n for _, n in stack))
    out: list[tuple[str, ...]] = []
    pos = 0
    for chunk in chunks:
        chunk_lines = chunk.split("\n")
        first = chunk_lines[0]
        at = next((i for i in range(pos, len(lines)) if lines[i].strip() == first.strip()), None)
        if at is None:
            out.append(())
            continue
        pos = at + 1
        offset = next((i for i, ln in enumerate(chunk_lines) if _definition_name(ln, language)), 0)
        out.append(stacks[min(at + offset, len(stacks) - 1)])
    return out


# --- Markdown structure (#80) ---

MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_MD_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")


def _update_fence(line: str, fence: tuple[str, int] | None) -> tuple[str, int] | None:
    """Track CommonMark fenced code blocks (char and minimum opening length)."""
    match = _MD_FENCE.match(line)
    if not match:
        return fence
    marker, info = match.group(1), match.group(2)
    ch, length = marker[0], len(marker)
    if fence is None:
        if ch == "`" and "`" in info:
            return None
        return (ch, length)
    open_ch, open_len = fence
    if ch == open_ch and length >= open_len and not info.strip():
        return None
    return fence


def _heading_title(raw: str) -> str:
    return re.sub(r"[`*_]", "", raw).strip()


def markdown_title(text: str) -> str | None:
    """The first level-1 heading outside fenced code, if any."""
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        new_fence = _update_fence(line, fence)
        if new_fence != fence:
            fence = new_fence
            continue
        match = None if fence is not None else _MD_HEADING.match(line)
        if match and len(match.group(1)) == 1:
            return _heading_title(match.group(2)) or None
    return None


def markdown_sections(text: str) -> list[tuple[tuple[str, ...], str]]:
    """(heading path, text) per section, split at headings outside fenced code.

    A section's text starts with its own heading line. A heading with no body of its own
    only appears in the path of the sections below it.
    """
    out: list[tuple[tuple[str, ...], str]] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []
    fence: tuple[str, int] | None = None

    def flush() -> None:
        body = "\n".join(buf).strip()
        heading_only = bool(buf) and _MD_HEADING.match(buf[0]) and not "\n".join(buf[1:]).strip()
        if body and not heading_only:
            out.append((tuple(t for _, t in path), body))
        buf.clear()

    for line in text.splitlines():
        fence = _update_fence(line, fence)
        match = None if fence is not None else _MD_HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, _heading_title(match.group(2))))
        buf.append(line)
    flush()
    return out


def chunk_markdown(
    text: str, size: int = 500, overlap: int = 50
) -> list[tuple[str, tuple[str, ...]]]:
    """Chunk Markdown at headings: (chunk, heading path) pairs.

    Adjacent sections with the same parent are packed together while they fit in `size`
    (the path is then their parent's); a section longer than `size` is split into
    sliding windows that all keep its path.
    """
    packed: list[tuple[tuple[str, ...], tuple[str, ...], str]] = []  # (parent, path, text)
    for path, body in markdown_sections(text):
        if packed:
            parent, last_path, last_body = packed[-1]
            if path[:-1] == parent and len(last_body) + 2 + len(body) <= size:
                common = last_path if last_path == path else parent
                packed[-1] = (parent, common, f"{last_body}\n\n{body}")
                continue
        packed.append((path[:-1], path, body))
    return [
        (piece, path)
        for _, path, body in packed
        for piece in chunk_text(body, size=size, overlap=overlap)
    ]


class _HTMLText(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "template", "head"})
    _BLOCK = frozenset(
        "p div br li tr h1 h2 h3 h4 h5 h6 section article header footer pre blockquote "
        "table ul ol dt dd title".split()
    )

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip = max(self._skip - 1, 0)
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """Visible text of an HTML document, one block element per line."""
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    lines = (re.sub(r"\s+", " ", line).strip() for line in "".join(parser.parts).splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def jsonl_records(text: str, name: str) -> list[str]:
    """One text per JSONL record: its "text" or "content" string field, else the whole record."""
    records: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name}: line {lineno} is not valid JSON ({exc.msg})") from exc
        field = rec
        if isinstance(rec, dict):
            # A null or non-string "text" falls back to "content" (not the whole record).
            text_field = rec.get("text")
            field = text_field if isinstance(text_field, str) else rec.get("content")
        records.append(field if isinstance(field, str) else json.dumps(rec, ensure_ascii=False))
    return records


def _pdf_pages(path: Path) -> list[str]:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PDF ingest requires the 'pdf' extra: pip install 'ragsql[pdf]' (or 'ragsql[docs]')"
        ) from exc
    try:
        return [page.extract_text() or "" for page in PdfReader(path).pages]
    except Exception as exc:  # pypdf raises many error types for malformed files
        raise ValueError(f"Cannot read PDF {path.name!r}: {exc}") from exc


Piece = tuple[str, dict[str, ScalarValue]]


def _section_pieces(
    sections: list[tuple[str, dict[str, ScalarValue]]], size: int, overlap: int
) -> list[Piece]:
    """Chunk each section on its own; every chunk carries its section's metadata."""
    return [
        (piece, dict(meta))
        for text, meta in sections
        for piece in chunk_text(text, size=size, overlap=overlap)
    ]


def _pdf_pieces(path: Path, size: int, overlap: int) -> list[Piece]:
    """PDF chunks as before (pages joined, so a chunk may span pages), with the page each
    chunk starts on as `page`."""
    pages = _pdf_pages(path)
    text = "\n\n".join(pages)
    starts, pos = [], 0
    for page in pages:
        starts.append(pos)
        pos += len(page) + 2
    out: list[Piece] = []
    page_no = 0
    for offset, piece in chunk_spans(text, size=size, overlap=overlap):
        while page_no + 1 < len(starts) and starts[page_no + 1] <= offset:
            page_no += 1
        out.append((piece, {"page": page_no + 1}))
    return out


CHUNK_STRATEGIES = ("size", "markdown")
CHUNK_PREFIXES = ("none", "title", "path")


def _load_pieces(
    path: Path,
    size: int,
    overlap: int,
    *,
    strategy: str = "size",
    prefix: str = "none",
    source: str | None = None,
) -> list[Piece]:
    """Extract a file's text by its suffix and chunk it; unknown suffixes are read as UTF-8.

    `strategy = "markdown"` chunks Markdown files at headings (other formats keep their
    loader). `prefix` puts a `[label]` line before each chunk (#80): the document title
    ("title"), or the most specific location the loader knows ("path": heading path for
    Markdown, enclosing definitions for code, heading / slide / sheet for Office files).
    """
    source = source or path.name
    suffix = path.suffix.lower()
    title = source
    paths: list[tuple[str, ...]] | None = None
    if suffix == ".pdf":
        pieces = _pdf_pieces(path, size, overlap)
    elif suffix in OFFICE_SUFFIXES:
        pieces = _section_pieces(office_sections(path), size, overlap)
    else:
        text = path.read_text(encoding="utf-8")
        if suffix in (".html", ".htm"):
            pieces = [(p, {}) for p in chunk_text(html_to_text(text), size=size, overlap=overlap)]
        elif suffix == ".jsonl":
            # Chunk each record on its own so no chunk mixes two records.
            pieces = [
                (piece, {})
                for record in jsonl_records(text, path.name)
                for piece in chunk_text(record, size=size, overlap=overlap)
            ]
        elif suffix in CODE_SUFFIXES:
            language = LANGUAGES.get(suffix)
            chunks = chunk_code(text, size=size, overlap=overlap, language=language)
            pieces = []
            for piece, symbol in zip(chunks, code_symbols(chunks, language), strict=True):
                meta: dict[str, ScalarValue] = {"language": language} if language else {}
                if symbol:
                    meta["symbol"] = symbol
                pieces.append((piece, meta))
            if prefix == "path":
                paths = [(source, *p) for p in code_paths(text, chunks, language)]
        elif suffix in MARKDOWN_SUFFIXES:
            title = markdown_title(text) or source
            if strategy == "markdown":
                pieces, paths = [], []
                for piece, heading_path in chunk_markdown(text, size=size, overlap=overlap):
                    pieces.append(
                        (piece, {"section": " > ".join(heading_path)} if heading_path else {})
                    )
                    paths.append(heading_path)
            else:
                pieces = [(p, {}) for p in chunk_text(text, size=size, overlap=overlap)]
        else:
            pieces = [(p, {}) for p in chunk_text(text, size=size, overlap=overlap)]
    if prefix == "none":
        return pieces
    out: list[Piece] = []
    for i, (piece, meta) in enumerate(pieces):
        label: tuple[str, ...] = (title,)
        if prefix == "path":
            if paths is not None and paths[i]:
                label = paths[i]
            else:
                where = next((meta[k] for k in ("heading", "slide", "sheet") if k in meta), None)
                if where is not None:
                    name = "slide " if "slide" in meta and "heading" not in meta else ""
                    label = (title, f"{name}{where}")
        out.append((f"[{' > '.join(str(x) for x in label)}]\n{piece}", meta))
    return out


def doc_id_for(doc_key: str) -> str:
    """A document's id: the hash of its root-relative path (full path outside the root)."""
    return hashlib.sha256(doc_key.encode("utf-8")).hexdigest()[:12]


def is_in_root_document(doc_id: str, source: str) -> bool:
    """Whether a stored document was ingested from inside the root.

    In-root documents hash their root-relative `source`; outside-root ones store only the
    file name but hash the full path, so the two never agree for them.
    """
    return doc_id == doc_id_for(source)


@dataclass(frozen=True)
class LoadReport:
    """What `load_report` found: every matched file's doc_id, the chunks, and what it left out.

    `skipped` holds (source, reason) for files that could not be read; their doc_ids are not
    listed, so their stored chunks stay. `ignored` counts files left out by `.gitignore` or
    the default ignore list (see `ragsql.ignore`).
    """

    doc_ids: list[str]
    chunks: list[TextChunk]
    skipped: list[tuple[str, str]] = field(default_factory=list)
    ignored: int = 0
    ignored_sources: frozenset[str] = frozenset()


def matched_doc_ids(
    pattern: str,
    *,
    base_dir: Path | None = None,
    allow_outside_root: bool = False,
    respect_gitignore: bool = True,
) -> list[str]:
    """The doc_ids of the files a pattern matches now, without reading them."""
    files, _ = _matched_files(pattern, base_dir, allow_outside_root, respect_gitignore)
    return [doc_id for _, _, doc_id in files]


def matched_sync_sources(
    pattern: str,
    *,
    base_dir: Path | None,
    allow_outside_root: bool,
    respect_gitignore: bool,
) -> tuple[set[str], frozenset[str]]:
    """Preview matched document IDs and excluded sources without reading file contents."""
    files, ignored = _matched_files(
        pattern, base_dir, allow_outside_root, respect_gitignore, allow_all_ignored=True
    )
    return {doc_id for _, _, doc_id in files}, frozenset(ignored)


def ignore_rules_for(pattern: str, root: Path, respect_gitignore: bool) -> IgnoreRules | None:
    """The ignore rules a pattern is matched with, or None when nothing is ignored.

    Only wildcard patterns are filtered: a file named literally is always read.
    """
    if not respect_gitignore or not glob.has_magic(pattern):
        return None
    return IgnoreRules(root)


def _can_escape_root(search_pattern: str, root: Path) -> bool:
    """True when `search_pattern` can match above `root`, treating `**` as 0 segments."""
    pat_path = Path(search_pattern)
    if not pat_path.is_absolute():
        return True
    parts = pat_path.parts
    first_magic = next(
        (i for i, part in enumerate(parts[1:], 1) if any(ch in "*?[" for ch in part)),
        len(parts),
    )
    literal = Path(os.path.normpath(str(Path(*parts[:first_magic]))))
    if not literal.is_relative_to(root):
        return True
    min_depth = len(literal.relative_to(root).parts)
    for part in parts[first_magic:]:
        if part in ("", "."):
            continue
        if part == "**":
            continue  # ** can match zero directories
        if part == "..":
            min_depth -= 1
            if min_depth < 0:
                return True
        else:
            min_depth += 1
    return False


def _matched_files(
    pattern: str,
    base_dir: Path | None,
    allow_outside_root: bool,
    respect_gitignore: bool = True,
    *,
    allow_all_ignored: bool = False,
) -> tuple[list[tuple[Path, str, str]], list[str]]:
    """(resolved path, stored source, doc_id) of every file the pattern matches, sorted, and
    the root-relative paths of matched files the ignore rules left out."""
    root = (base_dir or Path.cwd()).resolve()
    search_pattern = pattern if Path(pattern).is_absolute() else str(root / pattern)
    # Reject absolute / `..` escapes before globbing, so e.g. '/**/*' or '**/../..' never walks
    # outside the root (normpath alone treats `**` as cancelling `..`).
    if not allow_outside_root and _can_escape_root(search_pattern, root):
        raise ValueError(f"Path {pattern!r} is outside the allowed root directory")
    matched = sorted(p for p in glob.glob(search_pattern, recursive=True) if Path(p).is_file())
    if not matched:
        raise FileNotFoundError(f"No files matched pattern: {pattern!r}")
    rules = ignore_rules_for(pattern, root, respect_gitignore)
    out = []
    seen_doc_ids: set[str] = set()
    ignored: list[str] = []
    for raw_path in matched:
        # Check ignore rules on the matched path BEFORE resolving symlinks so ignored
        # directories (e.g. `venv/bin/python -> /usr/bin/...`) never crash INGEST.
        rel = Path(os.path.normpath(raw_path))
        rel_text = rel.relative_to(root).as_posix() if rel.is_relative_to(root) else None
        if rules is not None and rel_text is not None and rules.is_path_ignored(rel_text):
            ignored.append(rel_text)
            continue
        path = Path(raw_path).resolve()
        if not allow_outside_root and not path.is_relative_to(root):
            raise ValueError(f"Path {pattern!r} resolves outside the allowed root directory")
        try:
            display_source = path.relative_to(root).as_posix()
            doc_key = display_source  # root-relative: unique, and stable if the root moves
        except ValueError:
            # Outside root only the file name is shown (no local absolute path is stored),
            # but the id hashes the full path so a/readme.md and b/readme.md don't collide.
            display_source = path.name
            doc_key = path.as_posix()
        doc_id = doc_id_for(doc_key)
        if doc_id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc_id)
        out.append((path, display_source, doc_id))
    if not out and not allow_all_ignored:
        raise FileNotFoundError(
            f"All {len(ignored)} file(s) matching {pattern!r} are ignored by .gitignore or the "
            "default ignore list; add WITH (respect_gitignore = false) to ingest them"
        )
    return out, ignored


def load_and_chunk(
    pattern: str,
    *,
    size: int = 500,
    overlap: int = 50,
    base_dir: Path | None = None,
    allow_outside_root: bool = False,
    max_file_bytes: int = 10 * 1024 * 1024,
) -> tuple[int, list[TextChunk]]:
    """Load files matching a glob pattern and split them into deterministic chunks.

    Returns the number of matched files and the chunks; see `load_documents`.
    """
    doc_ids, chunks = load_documents(
        pattern,
        size=size,
        overlap=overlap,
        base_dir=base_dir,
        allow_outside_root=allow_outside_root,
        max_file_bytes=max_file_bytes,
    )
    return len(doc_ids), chunks


def load_documents(
    pattern: str,
    *,
    size: int = 500,
    overlap: int = 50,
    base_dir: Path | None = None,
    allow_outside_root: bool = False,
    max_file_bytes: int = 10 * 1024 * 1024,
) -> tuple[list[str], list[TextChunk]]:
    """Like `load_and_chunk`, but returns the doc_id of every matched file.

    A file that yields no chunks (empty or whitespace-only) still has its doc_id listed, so
    re-ingesting it can delete the chunks it had before. Any unreadable file raises.

    Unless `allow_outside_root` is set, every file must resolve (symlinks included) inside
    `base_dir` (default: the working directory).
    """
    report = load_report(
        pattern,
        size=size,
        overlap=overlap,
        base_dir=base_dir,
        allow_outside_root=allow_outside_root,
        max_file_bytes=max_file_bytes,
        skip_unreadable=False,
    )
    return report.doc_ids, report.chunks


def _skip_reason(exc: Exception, path: Path) -> str:
    """A skipped file's reason, without the local absolute path (only sources are shown)."""
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    return str(exc).replace(str(path), path.name)


def load_report(
    pattern: str,
    *,
    size: int = 500,
    overlap: int = 50,
    base_dir: Path | None = None,
    allow_outside_root: bool = False,
    max_file_bytes: int = 10 * 1024 * 1024,
    respect_gitignore: bool = True,
    skip_unreadable: bool = True,
    strategy: str = "size",
    prefix: str = "none",
    allow_all_ignored: bool = False,
) -> LoadReport:
    """Load and chunk every file a pattern matches, as `INGEST` does (#83).

    With `skip_unreadable`, a file that cannot be read (bad encoding, malformed PDF or
    Office file, missing extra, over the size limit) is reported in `skipped` and the rest
    still load. If every matched file fails, the first error is raised, so ingesting one
    bad file still fails loudly.
    """
    files, ignored = _matched_files(
        pattern,
        base_dir,
        allow_outside_root,
        respect_gitignore,
        allow_all_ignored=allow_all_ignored,
    )
    doc_ids: list[str] = []
    chunks: list[TextChunk] = []
    skipped: list[tuple[str, str]] = []
    first_error: Exception | None = None
    for path, display_source, doc_id in files:
        try:
            if path.stat().st_size > max_file_bytes:
                raise ValueError(
                    f"File {path.name!r} exceeds the {max_file_bytes}-byte ingest size limit"
                )
            pieces = _load_pieces(
                path, size, overlap, strategy=strategy, prefix=prefix, source=display_source
            )
        except UnicodeDecodeError as exc:
            if not skip_unreadable:
                raise
            first_error = first_error or exc
            skipped.append((display_source, "not UTF-8 text and not a supported format"))
            continue
        except (ValueError, RuntimeError, OSError) as exc:
            if not skip_unreadable:
                raise
            first_error = first_error or exc
            skipped.append((display_source, _skip_reason(exc, path)))
            continue
        doc_ids.append(doc_id)
        for idx, (piece, meta) in enumerate(pieces):
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}_{idx:04d}",
                    doc_id=doc_id,
                    source=display_source,
                    content=piece,
                    index=idx,
                    metadata=meta,
                )
            )
    if first_error is not None and not doc_ids:
        raise first_error
    return LoadReport(
        doc_ids=doc_ids,
        chunks=chunks,
        skipped=skipped,
        ignored=len(ignored),
        ignored_sources=frozenset(ignored),
    )
