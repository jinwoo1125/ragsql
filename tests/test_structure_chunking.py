"""Structure-aware chunking and path prefixes (#80): CHUNK BY (strategy, prefix)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragsql import Engine
from ragsql.chunker import (
    chunk_code,
    chunk_markdown,
    chunk_text,
    code_paths,
    markdown_sections,
    markdown_title,
)
from ragsql.planner import PlanError

DOC = """# Leave policy

Intro line.

## Carryover

### Limits

Up to 5 days until March 31.

### Exceptions

Ask your manager.

```python
# not a heading
x = 1
```

## Sick leave

Paid for 3 days.
"""


def test_markdown_sections_follow_headings_outside_fences() -> None:
    sections = markdown_sections(DOC)
    assert [path for path, _ in sections] == [
        ("Leave policy",),
        ("Leave policy", "Carryover", "Limits"),
        ("Leave policy", "Carryover", "Exceptions"),
        ("Leave policy", "Sick leave"),
    ]
    # "## Carryover" has no body of its own: it only lives in the paths below it.
    assert all(not text.startswith("## Carryover") for _, text in sections)
    assert "# not a heading" in sections[2][1]
    assert markdown_title(DOC) == "Leave policy"
    assert markdown_title("```\n# no\n```\ntext") is None


def test_chunk_markdown_packs_siblings_and_splits_long_sections() -> None:
    chunks = chunk_markdown(DOC, size=500, overlap=50)
    # Limits and Exceptions share a parent and fit together; the path becomes the parent.
    assert [path for _, path in chunks] == [
        ("Leave policy",),
        ("Leave policy", "Carryover"),
        ("Leave policy", "Sick leave"),
    ]
    assert chunks[1][0].startswith("### Limits") and "### Exceptions" in chunks[1][0]
    small = chunk_markdown(DOC, size=25, overlap=5)
    limits = [piece for piece, path in small if path[-1:] == ("Limits",)]
    assert len(limits) > 1 and all(len(p) <= 25 for p in limits)


def _sources(engine: Engine, sql: str) -> list[dict]:
    return engine.execute(sql).rows


def test_ingest_markdown_strategy_with_path_prefix(tmp_path: Path) -> None:
    (tmp_path / "leave.md").write_text(DOC, encoding="utf-8")
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM '*.md' INTO kb CHUNK BY (strategy = 'markdown', prefix = 'path')")
    rows = engine.execute("SELECT content, metadata FROM kb").rows
    assert [r["content"].split("\n", 1)[0] for r in rows] == [
        "[Leave policy]",
        "[Leave policy > Carryover]",
        "[Leave policy > Sick leave]",
    ]
    assert [r["metadata"].get("section") for r in rows] == [
        "Leave policy",
        "Leave policy > Carryover",
        "Leave policy > Sick leave",
    ]
    hit = engine.execute(
        "SELECT content FROM kb WHERE section = 'Leave policy > Sick leave' LIMIT 1"
    ).rows
    assert "Paid for 3 days." in hit[0]["content"]
    engine.close()


def test_title_prefix_keeps_size_chunks(tmp_path: Path) -> None:
    (tmp_path / "leave.md").write_text(DOC, encoding="utf-8")
    (tmp_path / "plain.txt").write_text("no title here", encoding="utf-8")
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM '*' INTO kb CHUNK BY (size = 80, overlap = 10, prefix = 'title')")
    rows = engine.execute("SELECT source, content FROM kb").rows
    md = [r["content"] for r in rows if r["source"] == "leave.md"]
    assert md == [f"[Leave policy]\n{c}" for c in chunk_text(DOC, size=80, overlap=10)]
    assert [r["content"] for r in rows if r["source"] == "plain.txt"] == [
        "[plain.txt]\nno title here"
    ]
    engine.close()


def test_defaults_are_unchanged(tmp_path: Path) -> None:
    (tmp_path / "leave.md").write_text(DOC, encoding="utf-8")
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM '*.md' INTO kb")
    rows = engine.execute("SELECT content, metadata FROM kb").rows
    assert [r["content"] for r in rows] == chunk_text(DOC, size=500, overlap=50)
    assert all(r["metadata"] == {} for r in rows)
    engine.close()


PY = '''import os


class Store:
    """A store."""

    def load(self, key):
        value = os.environ.get(key)
        return value

    def save(self, key, value):
        os.environ[key] = value


def main():
    return Store()
'''


def test_code_paths_by_indentation() -> None:
    chunks = chunk_code(PY, size=60, overlap=5, language="python")
    paths = code_paths(PY, chunks, "python")
    by_start = {c.split("\n")[0].strip(): p for c, p in zip(chunks, paths, strict=True)}
    assert by_start["def load(self, key):"] == ("Store", "load")
    assert by_start["def save(self, key, value):"] == ("Store", "save")
    assert by_start["def main():"] == ("main",)
    assert by_start["import os"] == ()


def test_code_path_prefix(tmp_path: Path) -> None:
    (tmp_path / "store.py").write_text(PY, encoding="utf-8")
    engine = Engine(base_dir=tmp_path)
    engine.execute(
        "INGEST FROM 'store.py' INTO kb CHUNK BY (size = 60, overlap = 5, prefix = 'path')"
    )
    firsts = [r["content"].split("\n", 1)[0] for r in engine.execute("SELECT content FROM kb").rows]
    assert "[store.py > Store > load]" in firsts
    assert "[store.py > main]" in firsts
    assert firsts[0] == "[store.py]"
    engine.close()


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ("strategy = 'semantic'", "CHUNK BY strategy must be one of"),
        ("prefix = 'summary'", "CHUNK BY prefix must be one of"),
        ("prefix = 1", "CHUNK BY prefix must be one of"),
    ],
)
def test_option_validation(option: str, message: str) -> None:
    engine = Engine()
    with pytest.raises(PlanError, match=message):
        engine.execute(f"INGEST FROM '*.md' INTO kb CHUNK BY ({option})")
    engine.close()


def test_explain_analyze_shows_the_options(tmp_path: Path) -> None:
    (tmp_path / "leave.md").write_text(DOC, encoding="utf-8")
    engine = Engine(base_dir=tmp_path)
    result = engine.execute(
        "EXPLAIN ANALYZE INGEST FROM '*.md' INTO kb "
        "CHUNK BY (strategy = 'markdown', prefix = 'title')"
    )
    load = next(s for s in result.steps if s.name == "LoadAndChunk")
    assert "strategy=markdown, prefix=title" in load.detail
    engine.close()


def test_office_path_prefix_uses_heading_and_slide(tmp_path: Path) -> None:
    from test_doc_loaders import _docx, _pptx

    _docx(tmp_path / "rules.docx", [("1", "연차 휴가"), (None, "최대 5일 이월")])
    _pptx(tmp_path / "deck.pptx", {"slide1.xml": ["요약"]}, ["slide1.xml"])
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM '*' INTO kb CHUNK BY (prefix = 'path')")
    firsts = {
        r["source"]: r["content"].split("\n", 1)[0]
        for r in engine.execute("SELECT source, content FROM kb").rows
    }
    assert firsts == {
        "rules.docx": "[rules.docx > 연차 휴가]",
        "deck.pptx": "[deck.pptx > slide 1]",
    }
    engine.close()


def test_code_paths_handles_repeated_decorators() -> None:
    src = (
        "class Service:\n"
        "    @property\n"
        "    def first(self):\n"
        f'        return "{"a" * 200}"\n\n'
        "    @property\n"
        "    def second(self):\n"
        f'        return "{"b" * 200}"\n'
    )
    chunks = chunk_code(src, size=260, overlap=20, language="python")
    paths = code_paths(src, chunks, "python")
    assert paths == [(), ("Service", "first"), ("Service", "second")] or paths == [
        ("Service",),
        ("Service", "first"),
        ("Service", "second"),
    ]


def test_markdown_nested_fences_preserve_sections_and_title() -> None:
    from ragsql.chunker import markdown_sections, markdown_title

    md = (
        "````markdown\n"
        "```python\n"
        "# not a title\n"
        "print(1)\n"
        "```\n"
        "````\n\n"
        "# Real Title\n\n"
        "Body text.\n"
    )
    assert markdown_title(md) == "Real Title"
    sections = markdown_sections(md)
    assert all("not a title" not in " > ".join(path) for path, _ in sections)
    assert any(path == ("Real Title",) for path, _ in sections)
