"""Real-world document loaders (#83): Office files, ignore rules, per-file errors, code."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from ragsql import Engine
from ragsql.chunker import chunk_code, code_symbols, load_documents, load_report
from ragsql.cli import format_result
from ragsql.engine import ExplainResult, IngestResult
from ragsql.planner import PlanError

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
P = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
REL = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"'


def _zip(path: Path, parts: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in parts.items():
            archive.writestr(name, text.encode("utf-8"))
    return path


def _docx(path: Path, paragraphs: list[tuple[str | None, str]]) -> Path:
    """paragraphs: (style id or None, text). Style "1" is a localized "heading 1"."""
    body = "".join(
        "<w:p>"
        + (f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else "")
        + f"<w:r><w:t>{text}</w:t></w:r></w:p>"
        for style, text in paragraphs
    )
    styles = (
        f"<w:styles {W}>"
        '<w:style w:styleId="1"><w:name w:val="heading 1"/></w:style>'
        '<w:style w:styleId="Body"><w:name w:val="Normal"/></w:style>'
        "</w:styles>"
    )
    return _zip(
        path,
        {
            "word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>",
            "word/styles.xml": styles,
        },
    )


def _pptx(path: Path, slides: dict[str, list[str]], order: list[str]) -> Path:
    """slides: part file name -> paragraphs; order: file names in presentation order."""
    rels = "".join(
        f'<Relationship Id="rId{i}" Target="slides/{name}"/>' for i, name in enumerate(order, 1)
    )
    ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i}"/>' for i in range(1, len(order) + 1))
    parts = {
        "ppt/presentation.xml": f"<p:presentation {P} {R}><p:sldIdLst>{ids}</p:sldIdLst>"
        "</p:presentation>",
        "ppt/_rels/presentation.xml.rels": f"<Relationships {REL}>{rels}</Relationships>",
    }
    for name, paras in slides.items():
        body = "".join(f"<a:p><a:r><a:t>{t}</a:t></a:r></a:p>" for t in paras)
        parts[f"ppt/slides/{name}"] = f"<p:sld {P} {A}><p:cSld>{body}</p:cSld></p:sld>"
    return _zip(path, parts)


def _xlsx(path: Path) -> Path:
    shared = f"<sst {S}><si><t>항목</t></si><si><t>한도</t></si><si><t>식대</t></si></sst>"
    sheet = (
        f"<worksheet {S}><sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="C2"><v>12000</v></c></row>'
        '<row r="3"><c r="A3" t="inlineStr"><is><t>교통비</t></is></c></row>'
        "</sheetData></worksheet>"
    )
    return _zip(
        path,
        {
            "xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="경비" sheetId="1" '
            'r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" '
            'Target="worksheets/sheet1.xml"/></Relationships>',
            "xl/worksheets/sheet1.xml": sheet,
            "xl/sharedStrings.xml": shared,
        },
    )


def _chunks(tmp_path: Path, pattern: str, **kw):
    _, chunks = load_documents(pattern, base_dir=tmp_path, **kw)
    return chunks


def test_docx_sections_by_heading_with_korean_text(tmp_path: Path) -> None:
    _docx(
        tmp_path / "규정.docx",
        [
            (None, "머리말 문단"),
            ("1", "연차 휴가"),
            ("Body", "연차는 최대 5일까지 이월할 수 있다."),
            ("1", "경비 정산"),
            (None, "식대 한도는 1만 2천 원이다."),
        ],
    )
    chunks = _chunks(tmp_path, "*.docx")
    assert [(c.content, dict(c.metadata)) for c in chunks] == [
        ("머리말 문단", {}),
        ("연차 휴가\n\n연차는 최대 5일까지 이월할 수 있다.", {"heading": "연차 휴가"}),
        ("경비 정산\n\n식대 한도는 1만 2천 원이다.", {"heading": "경비 정산"}),
    ]


def test_pptx_follows_presentation_order(tmp_path: Path) -> None:
    _pptx(
        tmp_path / "deck.pptx",
        {"slide1.xml": ["둘째 장"], "slide2.xml": ["첫 장", "부제목"], "slide3.xml": []},
        order=["slide2.xml", "slide1.xml", "slide3.xml"],
    )
    chunks = _chunks(tmp_path, "deck.pptx")
    assert [(c.content, dict(c.metadata)) for c in chunks] == [
        ("첫 장\n부제목", {"slide": 1}),
        ("둘째 장", {"slide": 2}),
    ]


def test_xlsx_rows_as_tab_separated_text(tmp_path: Path) -> None:
    _xlsx(tmp_path / "budget.xlsx")
    chunks = _chunks(tmp_path, "budget.xlsx")
    assert [(c.content, dict(c.metadata)) for c in chunks] == [
        ("항목\t한도\n식대\t12000\n교통비", {"sheet": "경비"}),
    ]


def test_pdf_chunks_record_their_start_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ragsql.chunker as chunker

    pages = ["alpha " * 30, "beta " * 30, "gamma"]
    monkeypatch.setattr(chunker, "_pdf_pages", lambda path: pages)
    (tmp_path / "doc.pdf").write_bytes(b"%PDF")
    chunks = _chunks(tmp_path, "doc.pdf", size=100, overlap=0)
    text = "\n\n".join(pages)
    # Chunk text is unchanged from before #83 (pages joined); only the metadata is new.
    assert [c.content for c in chunks] == chunker.chunk_text(text, size=100, overlap=0)
    for c in chunks:
        assert pages[c.metadata["page"] - 1].strip()[:4] in c.content[:10]


def test_mixed_folder_ingests_everything_readable(tmp_path: Path) -> None:
    from test_formats import _minimal_pdf

    (tmp_path / "folder").mkdir()
    tmp_path = tmp_path / "folder"
    (tmp_path / "manual.pdf").write_bytes(_minimal_pdf("Security badge required"))
    _docx(tmp_path / "policy.docx", [("1", "Leave"), (None, "Carry over up to five days.")])
    _pptx(tmp_path / "deck.pptx", {"slide1.xml": ["Quarterly badge audit"]}, ["slide1.xml"])
    (tmp_path / "notes.md").write_text("# Notes\nRemote work twice a week.", encoding="utf-8")
    (tmp_path / "app.py").write_text("def expense_limit():\n    return 50000\n")
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfe\x00binary")
    (tmp_path / "broken.docx").write_bytes(b"not a zip")

    engine = Engine(base_dir=tmp_path.parent)
    result = engine.execute("INGEST FROM './folder/**/*' INTO kb")
    assert isinstance(result, IngestResult)
    assert result.files_loaded == 5
    assert dict(result.files_skipped) == {
        "folder/blob.bin": "not UTF-8 text and not a supported format",
        "folder/broken.docx": "Cannot read DOCX 'broken.docx': File is not a zip file",
    }
    text = format_result(result)
    assert "Skipped 2 unreadable file(s):\n  - folder/blob.bin: " in text

    rows = engine.execute("SELECT source, metadata FROM kb").rows
    meta = {r["source"]: r["metadata"] for r in rows}
    assert meta["folder/manual.pdf"] == {"page": 1}
    assert meta["folder/policy.docx"] == {"heading": "Leave"}
    assert meta["folder/deck.pptx"] == {"slide": 1}
    assert meta["folder/app.py"] == {"language": "python", "symbol": "expense_limit"}
    assert meta["folder/notes.md"] == {}
    hit = engine.execute("SELECT source FROM kb WHERE slide = 1 AND content KEYWORD MATCH 'badge'")
    assert [r["source"] for r in hit.rows] == ["folder/deck.pptx"]
    engine.close()


def test_one_unreadable_file_alone_still_fails(tmp_path: Path) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfe\x00binary")
    engine = Engine(base_dir=tmp_path)
    with pytest.raises(UnicodeDecodeError):
        engine.execute("INGEST FROM '*.bin' INTO kb")
    engine.close()


def test_skipped_file_keeps_its_stored_chunks(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.md").write_text("beta", encoding="utf-8")
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM '*.md' INTO kb")
    (tmp_path / "b.md").write_bytes(b"\xff\xfe")
    result = engine.execute("INGEST FROM '*.md' INTO kb SYNC")
    assert result.files_skipped == (("b.md", "not UTF-8 text and not a supported format"),)
    assert sorted(r["source"] for r in engine.execute("SELECT source FROM kb").rows) == [
        "a.md",
        "b.md",
    ]
    engine.close()


def test_zip_bomb_part_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ragsql.office as office

    monkeypatch.setattr(office, "_MAX_PART_BYTES", 10)
    _docx(tmp_path / "big.docx", [(None, "long enough body text")])
    (tmp_path / "ok.md").write_text("fine", encoding="utf-8")
    report = load_report("*", base_dir=tmp_path)
    assert [s for s, _ in report.skipped] == ["big.docx"]
    assert "expands to" in report.skipped[0][1]


# --- ignore rules ---


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / ".gitignore").write_text("secret/\n*.log\n!keep.log\n", encoding="utf-8")
    for rel in [
        "README.md",
        "src/main.py",
        "secret/token.md",
        "debug.log",
        "keep.log",
        "node_modules/pkg/index.js",
        "docs/.gitignore",
        "docs/guide.md",
        "docs/draft.md",
        "uv.lock",
    ]:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"content of {rel}\n", encoding="utf-8")
    (tmp_path / "docs/.gitignore").write_text("draft.md\n", encoding="utf-8")
    return tmp_path


def _sources(engine: Engine) -> list[str]:
    return sorted({r["source"] for r in engine.execute("SELECT source FROM kb").rows})


def test_ingest_skips_ignored_files(repo: Path) -> None:
    engine = Engine(base_dir=repo)
    result = engine.execute("INGEST FROM '**/*' INTO kb")
    assert _sources(engine) == ["README.md", "docs/guide.md", "keep.log", "src/main.py"]
    # secret/token.md, debug.log, docs/draft.md, node_modules/pkg/index.js and uv.lock.
    # (glob never matches the hidden .gitignore files.)
    assert result.files_ignored == 5
    assert "Ignored 5 file(s)" in format_result(result)
    engine.close()


def test_respect_gitignore_false_reads_everything(repo: Path) -> None:
    engine = Engine(base_dir=repo)
    engine.execute("INGEST FROM '**/*.md' INTO kb WITH (respect_gitignore = false)")
    assert _sources(engine) == ["README.md", "docs/draft.md", "docs/guide.md", "secret/token.md"]
    engine.close()


def test_literal_path_is_read_even_if_ignored(repo: Path) -> None:
    engine = Engine(base_dir=repo)
    engine.execute("INGEST FROM 'secret/token.md' INTO kb")
    assert _sources(engine) == ["secret/token.md"]
    engine.close()


def test_all_matches_ignored_explains_the_opt_out(repo: Path) -> None:
    engine = Engine(base_dir=repo)
    with pytest.raises(FileNotFoundError, match=r"respect_gitignore = false"):
        engine.execute("INGEST FROM 'secret/*' INTO kb")
    engine.close()


def test_sync_prunes_newly_ignored_documents_only_under_its_pattern(repo: Path) -> None:
    (repo / "docs/.gitignore").unlink()
    engine = Engine(base_dir=repo)
    engine.execute("INGEST FROM 'docs/*.md' INTO kb")
    engine.execute("INGEST FROM 'secret/token.md' INTO kb")
    (repo / "docs/.gitignore").write_text("draft.md\n")
    stmt = "INGEST FROM 'docs/*.md' INTO kb SYNC"
    preview = engine.execute(f"EXPLAIN {stmt}")
    assert isinstance(preview, ExplainResult)
    prune = next(s for s in preview.steps if s.name == "Prune")
    assert prune.output_count == 1
    assert "docs/draft.md" in prune.detail
    assert _sources(engine) == ["docs/draft.md", "docs/guide.md", "secret/token.md"]
    result = engine.execute(stmt)
    assert isinstance(result, IngestResult)
    assert result.documents_pruned == 1
    assert result.files_ignored == 1
    assert _sources(engine) == ["docs/guide.md", "secret/token.md"]
    assert (repo / "docs/draft.md").is_file()
    assert all(
        row["score"] == 0.0
        for row in engine.execute("SELECT * FROM kb WHERE content KEYWORD MATCH 'draft'").rows
    )
    engine.close()


def test_sync_when_every_match_is_ignored(repo: Path) -> None:
    stmt = "INGEST FROM 'node_modules/**/*.js' INTO kb"
    engine = Engine(base_dir=repo)
    engine.execute(f"{stmt} WITH (respect_gitignore = false) SYNC")
    assert _sources(engine) == ["node_modules/pkg/index.js"]
    preview = engine.execute(f"EXPLAIN {stmt} SYNC")
    assert isinstance(preview, ExplainResult)
    assert next(s for s in preview.steps if s.name == "Prune").output_count == 1
    result = engine.execute(f"{stmt} SYNC")
    assert isinstance(result, IngestResult)
    assert (result.files_loaded, result.files_ignored, result.documents_pruned) == (0, 1, 1)
    assert _sources(engine) == []
    engine.close()


def test_sync_ignoring_symlink_does_not_prune_manually_ingested_target(repo: Path) -> None:
    try:
        (repo / "docs/alias.md").symlink_to(repo / "docs/guide.md")
    except (NotImplementedError, OSError):
        pytest.skip("symlinks unavailable")
    (repo / "docs/.gitignore").write_text("alias.md\n")
    engine = Engine(base_dir=repo)
    engine.execute("INGEST FROM 'docs/guide.md' INTO kb")
    result = engine.execute("INGEST FROM 'docs/a*.md' INTO kb SYNC")
    assert isinstance(result, IngestResult)
    assert (result.files_ignored, result.documents_pruned) == (1, 0)
    assert _sources(engine) == ["docs/guide.md"]
    engine.close()


def test_ingest_option_validation() -> None:
    engine = Engine()
    with pytest.raises(PlanError, match="Unknown INGEST WITH option"):
        engine.execute("INGEST FROM '*' INTO kb WITH (recursive = true)")
    with pytest.raises(PlanError, match="respect_gitignore must be TRUE or FALSE"):
        engine.execute("INGEST FROM '*' INTO kb WITH (respect_gitignore = 'no')")
    engine.close()


def test_with_metadata_overrides_loader_metadata(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM 'a.py' INTO kb WITH METADATA (language = 'py3', team = 'core')")
    rows = engine.execute("SELECT metadata FROM kb").rows
    assert rows[0]["metadata"] == {"language": "py3", "symbol": "f", "team": "core"}
    engine.close()


# --- per-language code chunking ---

JAVA = """package demo;

public class LeaveService {
    private final int max = 5;

    /** Carry over unused days. */
    public int carryOver(int days) {
        return Math.min(days, max);
    }

    @Override
    public String toString() {
        return "LeaveService(" + max + ")";
    }

    static <T> List<T> copy(List<T> items) {
        return new ArrayList<>(items);
    }
}
"""


def test_oversized_java_class_splits_at_methods() -> None:
    chunks = chunk_code(JAVA, size=120, overlap=10, language="java")
    assert all(len(c) <= 120 for c in chunks)
    assert any(
        c.startswith("/** Carry over unused days. */\n    public int carryOver") for c in chunks
    )
    assert any(c.startswith("@Override\n    public String toString()") for c in chunks)
    assert code_symbols(chunks, "java") == [None, "LeaveService", "carryOver", "toString", "copy"]
    # Without a language the old sliding-window fallback is used.
    assert chunk_code(JAVA, size=120, overlap=10) != chunks


@pytest.mark.parametrize(
    ("language", "source", "names"),
    [
        ("python", "class A:\n    async def run(self):\n        pass\n", ["A", "run"]),
        (
            "typescript",
            "export interface Opts { a: number }\nexport const make = async (o: Opts) => o\n"
            "export default class Svc {\n  async load(id: string): Promise<void> {\n  }\n}\n",
            ["Opts", "make", "Svc", "load"],
        ),
        (
            "javascript",
            "function a() {}\nconst b = x => x\nif (ok) {\n}\n",
            ["a", "b"],
        ),
        (
            "go",
            "type Store struct{}\n\nfunc (s *Store) Get(k string) {}\nfunc main() {}\n",
            ["Store", "Get", "main"],
        ),
        (
            "rust",
            "pub struct Cache;\nimpl<T> Cache {\n    pub async fn get(&self) {}\n}\nfn main() {}\n",
            ["Cache", "Cache", "get", "main"],
        ),
    ],
)
def test_definition_names_per_language(language: str, source: str, names: list[str]) -> None:
    from ragsql.chunker import _definition_name

    found = [n for n in (_definition_name(line, language) for line in source.split("\n")) if n]
    assert found == names


def test_code_chunk_inherits_symbol_it_continues() -> None:
    body = "\n".join(f"    v{i} = {i}" for i in range(30))
    source = f"def big():\n{body}\n"
    chunks = chunk_code(source, size=80, overlap=0, language="python")
    assert len(chunks) > 2
    assert set(code_symbols(chunks, "python")) == {"big"}


def test_long_lines_never_reach_the_definition_patterns() -> None:
    import time

    from ragsql.chunker import _definition_name

    line = "    public " + "a " * 100_000  # 200 KB, no parenthesis: worst case for the regexes
    t0 = time.perf_counter()
    for language in ("java", "csharp", "c", "cpp", "typescript"):
        assert _definition_name(line, language) is None
    assert time.perf_counter() - t0 < 0.5


def test_skip_reason_hides_the_local_path(tmp_path: Path) -> None:
    from ragsql.chunker import _skip_reason

    path = tmp_path / "x.pdf"
    assert _skip_reason(ValueError(f"bad file {path}"), path) == "bad file x.pdf"
    assert _skip_reason(PermissionError(13, "Permission denied", str(path)), path) == (
        "Permission denied"
    )


def test_ingest_skips_ignored_venv_symlinks_and_dedups_in_root_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_text("outside", encoding="utf-8")
    (root / "v2.md").write_text("hello world", encoding="utf-8")
    (root / "venv" / "bin").mkdir(parents=True)
    try:
        (root / "venv" / "bin" / "python").symlink_to(outside)
        (root / "latest.md").symlink_to(root / "v2.md")
    except OSError:
        pytest.skip("symlinks not supported on this platform")

    engine = Engine(base_dir=root)
    res = engine.execute("INGEST FROM '**/*' INTO kb")
    assert res.files_loaded == 1  # type: ignore[union-attr]
    assert res.files_ignored >= 1  # type: ignore[union-attr]
    engine.close()


def test_ingest_blocks_traversal_after_wildcard(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret.md").write_text("secret", encoding="utf-8")
    with pytest.raises(ValueError, match="outside the allowed root"):
        load_documents("**/**/**/../../../secret.md", base_dir=root)


def test_docx_outline_level_9_and_alternate_content_and_textbox(tmp_path: Path) -> None:
    MC = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
    doc = (
        f"<w:document {W} {MC}><w:body>"
        '<w:p><w:pPr><w:outlineLvl w:val="0"/></w:pPr><w:r><w:t>Real Heading</w:t></w:r></w:p>'
        '<w:p><w:pPr><w:outlineLvl w:val="9"/></w:pPr><w:r><w:t>Body text</w:t></w:r></w:p>'
        "<w:p><w:r><w:t>Outer</w:t></w:r>"
        "<mc:AlternateContent>"
        "<mc:Choice><w:r><w:txbxContent><w:p><w:r><w:t>BoxText</w:t></w:r></w:p>"
        "</w:txbxContent></w:r></mc:Choice>"
        "<mc:Fallback><w:r><w:txbxContent><w:p><w:r><w:t>FallbackText</w:t></w:r></w:p>"
        "</w:txbxContent></w:r></mc:Fallback>"
        "</mc:AlternateContent></w:p>"
        "</w:body></w:document>"
    )
    _zip(tmp_path / "edge.docx", {"word/document.xml": doc})
    chunks = _chunks(tmp_path, "edge.docx")
    assert len(chunks) == 1
    assert dict(chunks[0].metadata) == {"heading": "Real Heading"}
    assert chunks[0].content.count("BoxText") == 1
    assert "FallbackText" not in chunks[0].content


def test_office_streaming_limits_and_corrupt_zlib_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zlib

    from ragsql import office

    # Duplicate slide references are deduplicated.
    _pptx(
        tmp_path / "dup.pptx",
        {"slide1.xml": ["only once"]},
        ["slide1.xml", "slide1.xml", "slide1.xml"],
    )
    dup_chunks = _chunks(tmp_path, "dup.pptx")
    assert len(dup_chunks) == 1 and dup_chunks[0].content == "only once"

    # Total text budget blocks amplification.
    _xlsx(tmp_path / "big.xlsx")
    monkeypatch.setattr(office, "_MAX_TEXT_CHARS", 2)
    with pytest.raises(ValueError, match="extracted text exceeds"):
        office.office_sections(tmp_path / "big.xlsx")

    # Total byte budget blocks multi-part expansion.
    monkeypatch.setattr(office, "_MAX_TEXT_CHARS", 16 * 1024 * 1024)
    monkeypatch.setattr(office, "_MAX_TOTAL_BYTES", 50)
    with pytest.raises(ValueError, match="archive expands beyond"):
        office.office_sections(tmp_path / "big.xlsx")

    # zlib.error during decompression is wrapped as ValueError.
    def boom(*_a, **_kw):  # type: ignore[no-untyped-def]
        raise zlib.error("corrupt deflate stream")

    monkeypatch.setattr(office, "_xml", boom)
    with pytest.raises(ValueError, match="Cannot read XLSX"):
        office.office_sections(tmp_path / "big.xlsx")
