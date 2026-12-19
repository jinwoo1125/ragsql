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
            # Prefer breaking on paragraph or whitespace in the second half of the window
            min_break = start + max(size // 2, 1)
            cut = cleaned.rfind("\n\n", min_break, end)
            if cut == -1:
                cut = cleaned.rfind("\n", min_break, end)
            if cut == -1:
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


def _load_pieces(path: Path, size: int, overlap: int) -> list[Piece]:
    """Extract a file's text by its suffix and chunk it; unknown suffixes are read as UTF-8."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_pieces(path, size, overlap)
    if suffix in OFFICE_SUFFIXES:
        return _section_pieces(office_sections(path), size, overlap)
    text = path.read_text(encoding="utf-8")
    if suffix in (".html", ".htm"):
        return [(p, {}) for p in chunk_text(html_to_text(text), size=size, overlap=overlap)]
    if suffix == ".jsonl":
        # Chunk each record on its own so no chunk mixes two records.
        return [
            (piece, {})
            for record in jsonl_records(text, path.name)
            for piece in chunk_text(record, size=size, overlap=overlap)
        ]
    if suffix in CODE_SUFFIXES:
        language = LANGUAGES.get(suffix)
        chunks = chunk_code(text, size=size, overlap=overlap, language=language)
        out: list[Piece] = []
        for piece, symbol in zip(chunks, code_symbols(chunks, language), strict=True):
            meta: dict[str, ScalarValue] = {"language": language} if language else {}
            if symbol:
                meta["symbol"] = symbol
            out.append((piece, meta))
        return out
    return [(p, {}) for p in chunk_text(text, size=size, overlap=overlap)]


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


def ignore_rules_for(pattern: str, root: Path, respect_gitignore: bool) -> IgnoreRules | None:
    """The ignore rules a pattern is matched with, or None when nothing is ignored.

    Only wildcard patterns are filtered: a file named literally is always read.
    """
    if not respect_gitignore or not glob.has_magic(pattern):
        return None
    return IgnoreRules(root)


def _matched_files(
    pattern: str, base_dir: Path | None, allow_outside_root: bool, respect_gitignore: bool = True
) -> tuple[list[tuple[Path, str, str]], int]:
    """(resolved path, stored source, doc_id) of every file the pattern matches, sorted, and
    how many matched files the ignore rules left out."""
    root = (base_dir or Path.cwd()).resolve()
    search_pattern = pattern if Path(pattern).is_absolute() else str(root / pattern)
    # Reject absolute / `..` escapes before globbing, so e.g. '/**/*' never walks the filesystem.
    if not allow_outside_root and not Path(os.path.normpath(search_pattern)).is_relative_to(root):
        raise ValueError(f"Path {pattern!r} is outside the allowed root directory")
    matched = sorted(p for p in glob.glob(search_pattern, recursive=True) if Path(p).is_file())
    if not matched:
        raise FileNotFoundError(f"No files matched pattern: {pattern!r}")
    rules = ignore_rules_for(pattern, root, respect_gitignore)
    out = []
    ignored = 0
    for raw_path in matched:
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
        else:
            # The matched path itself (not its symlink target) decides, as git would.
            rel = Path(os.path.normpath(raw_path))
            rel_text = rel.relative_to(root).as_posix() if rel.is_relative_to(root) else None
            if rules is not None and rel_text is not None and rules.is_path_ignored(rel_text):
                ignored += 1
                continue
        out.append((path, display_source, doc_id_for(doc_key)))
    if not out:
        raise FileNotFoundError(
            f"All {ignored} file(s) matching {pattern!r} are ignored by .gitignore or the "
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
) -> LoadReport:
    """Load and chunk every file a pattern matches, as `INGEST` does (#83).

    With `skip_unreadable`, a file that cannot be read (bad encoding, malformed PDF or
    Office file, missing extra, over the size limit) is reported in `skipped` and the rest
    still load. If every matched file fails, the first error is raised, so ingesting one
    bad file still fails loudly.
    """
    files, ignored = _matched_files(pattern, base_dir, allow_outside_root, respect_gitignore)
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
            pieces = _load_pieces(path, size, overlap)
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
    return LoadReport(doc_ids=doc_ids, chunks=chunks, skipped=skipped, ignored=ignored)
