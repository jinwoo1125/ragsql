import asyncio
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

from ragsql import Engine  # noqa: E402
from ragsql.cli import _build_providers  # noqa: E402
from ragsql.mcp_server import build_server  # noqa: E402
from ragsql.providers import OpenAICompatEmbeddingProvider, OpenAICompatLLMProvider  # noqa: E402


def _write_docs(root: Path) -> None:
    docs = root / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text("연차 이월은 최대 5일까지 가능합니다.", encoding="utf-8")
    (docs / "remote.md").write_text("재택근무는 주 2회까지 신청할 수 있습니다.", encoding="utf-8")


def _call(server, sql: str):  # type: ignore[no-untyped-def]
    async def run():  # type: ignore[no-untyped-def]
        async with Client(server) as client:
            return await client.call_tool("execute", {"sql": sql})

    return asyncio.run(run())


def _text(result) -> str:  # type: ignore[no-untyped-def]
    return "\n".join(block.text for block in result.content)


def test_lists_search_list_and_execute_tools() -> None:
    server = build_server(Engine())

    async def run():  # type: ignore[no-untyped-def]
        async with Client(server) as client:
            return await client.list_tools()

    tools = {t.name: t for t in asyncio.run(run()).tools}
    assert sorted(tools) == ["execute", "list_collections", "search"]
    assert "HYBRID MATCH" in (tools["execute"].description or "")
    assert tools["execute"].input_schema["required"] == ["sql"]
    assert tools["search"].input_schema["required"] == ["query"]


def test_execute_ingest_select_and_ask(tmp_path: Path) -> None:
    _write_docs(tmp_path)
    server = build_server(Engine(base_dir=tmp_path))

    ingest = _call(server, "INGEST FROM 'docs/*.md' INTO kb")
    assert not ingest.is_error
    assert "Ingested 2 chunk(s)" in _text(ingest)

    select = _call(
        server,
        "SELECT source, SCORE() AS score FROM kb WHERE content HYBRID MATCH '재택근무' LIMIT 1",
    )
    assert not select.is_error
    assert "docs/remote.md" in _text(select)

    ask = _call(
        server,
        "ASK '연차 이월 며칠?' WITH CONTEXT "
        "(SELECT content, source FROM kb WHERE content HYBRID MATCH '연차 이월' LIMIT 1) "
        "WITH CITATIONS",
    )
    assert not ask.is_error
    assert "Citations:" in _text(ask)
    assert "docs/leave.md" in _text(ask)


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELEC * FROM kb", "Syntax error"),
        ("SELECT * FROM kb LIMIT 5 RERANK TOP 3", "RERANK requires"),
        ("SELECT * FROM missing_collection", "does not exist"),
    ],
)
def test_errors_are_readable_by_agent(sql: str, expected: str) -> None:
    result = _call(build_server(Engine()), sql)
    assert result.is_error
    assert expected in _text(result)


def test_stdio_subprocess_mcp_end_to_end(tmp_path: Path) -> None:
    _write_docs(tmp_path)
    db_file = tmp_path / "agent_kb.duckdb"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "ragsql.cli", "mcp", "--db", str(db_file)],
        cwd=str(tmp_path),
    )

    async def run() -> tuple[str, str]:
        async with Client(params) as client:
            r1 = await client.call_tool("execute", {"sql": "INGEST FROM 'docs/*.md' INTO kb"})
            r2 = await client.call_tool(
                "execute",
                {
                    "sql": (
                        "SELECT source, SCORE() AS s FROM kb "
                        "WHERE content HYBRID MATCH '연차 이월' LIMIT 1"
                    )
                },
            )
            return _text(r1), _text(r2)

    ingest_out, select_out = asyncio.run(run())
    assert "Ingested 2 chunk(s)" in ingest_out
    assert "docs/leave.md" in select_out
    assert db_file.exists()


def test_cli_provider_builder_options() -> None:
    assert _build_providers("mock", None, None) == {}

    ollama_kw = _build_providers("ollama", "bge-m3", "qwen2.5")
    assert isinstance(ollama_kw["embedder"], OpenAICompatEmbeddingProvider)
    assert isinstance(ollama_kw["llm"], OpenAICompatLLMProvider)
    assert ollama_kw["embedder"].base_url == "http://localhost:11434/v1"
    assert ollama_kw["embedder"].default_model == "bge-m3"
    assert ollama_kw["llm"].default_model == "qwen2.5"


def test_mcp_returns_full_chunk_content_untruncated(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    long_text = "연차 이월 규정 " + " ".join(f"word{i}" for i in range(60)) + " END_MARKER"
    assert len(long_text) > 200
    (docs / "long.md").write_text(long_text, encoding="utf-8")
    server = build_server(Engine(base_dir=tmp_path))

    _call(server, "INGEST FROM 'docs/*.md' INTO kb")
    result = _call(server, "SELECT content FROM kb WHERE content KEYWORD MATCH '연차' LIMIT 1")
    assert not result.is_error
    assert long_text in _text(result)

    explain = _call(
        server,
        "EXPLAIN ANALYZE SELECT content FROM kb WHERE content KEYWORD MATCH '연차' LIMIT 1",
    )
    assert long_text in _text(explain)


def test_mcp_ingest_outside_root_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "root").mkdir()
    (tmp_path / "secret.md").write_text("secret", encoding="utf-8")
    server = build_server(Engine(base_dir=tmp_path / "root"))
    for sql in ("INGEST FROM '../secret.md' INTO kb", "INGEST FROM '/etc/hosts' INTO kb"):
        result = _call(server, sql)
        assert result.is_error
        assert "outside the allowed root" in _text(result)


def test_execute_description_no_longer_advertises_absolute_paths() -> None:
    from ragsql.mcp_server import EXECUTE_DESCRIPTION

    assert "absolute paths also work" not in EXECUTE_DESCRIPTION
    assert "must stay inside" in EXECUTE_DESCRIPTION


def _tool(server, name: str, args: dict):  # type: ignore[no-untyped-def]
    async def run():  # type: ignore[no-untyped-def]
        async with Client(server) as client:
            return await client.call_tool(name, args)

    return asyncio.run(run())


@pytest.mark.parametrize("mode", ["hybrid", "vector", "keyword"])
def test_search_tool_equals_the_select_it_stands_for(tmp_path: Path, mode: str) -> None:
    import json

    from ragsql.mcp_server import search_sql

    _write_docs(tmp_path)
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM 'docs/*.md' INTO kb WITH METADATA (team = 'hr')")
    server = build_server(engine, default_collection="kb")
    got = _tool(server, "search", {"query": "재택근무 신청", "k": 2, "mode": mode})
    assert not got.is_error
    rows = json.loads(_text(got))
    sql = search_sql("재택근무 신청", "kb", k=2, mode=mode)
    expected = engine.execute(sql, optimize=False).rows  # type: ignore[union-attr]
    assert [r["chunk_id"] for r in rows] == [r["chunk_id"] for r in expected]
    assert set(rows[0]) == {"chunk_id", "source", "score", "content"}
    assert rows[0]["source"] == "docs/remote.md"


def test_search_tool_filters_window_and_errors(tmp_path: Path) -> None:
    import json

    _write_docs(tmp_path)
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM 'docs/leave.md' INTO kb WITH METADATA (team = 'hr')")
    engine.execute("INGEST FROM 'docs/remote.md' INTO kb WITH METADATA (team = 'it')")
    server = build_server(engine)
    filtered = _tool(
        server,
        "search",
        {"query": "규정", "collection": "kb", "filters": {"team": "it"}, "window": 1},
    )
    assert [r["source"] for r in json.loads(_text(filtered))] == ["docs/remote.md"]
    assert _tool(server, "search", {"query": "x"}).is_error  # no collection, nothing watched
    bad_key = _tool(server, "search", {"query": "x", "collection": "kb", "filters": {"a b": 1}})
    assert bad_key.is_error and "invalid filter key" in _text(bad_key)
    injected = _tool(server, "search", {"query": "x' OR '1", "collection": "kb"})
    assert not injected.is_error  # quotes are escaped, not interpreted


def test_search_sql_escapes_backslashes_and_validates_literals() -> None:
    from mcp.server.mcpserver.exceptions import ToolError

    from ragsql import build_plan, parse
    from ragsql.mcp_server import search_sql

    # H1: backslash + quote cannot break out of the string literal or drop LIMIT.
    sql = search_sql("test", "docs", filters={"a": "\\", "b": " OR chunk_id IS NOT NULL --"})
    plan = build_plan(parse(sql))
    assert plan.search is not None and plan.search.query == "test"
    assert plan.candidate_limit == 5

    # Round-trip Windows paths, escaped quotes, and double backslashes.
    for value in (r"C:\docs\\", r"C:\docs\\", r"a\'b", r"\\server\share", "it's ok"):
        parsed = parse(search_sql(value, "docs", filters={"p": value}))
        built = build_plan(parsed)
        assert built.search is not None and built.search.query == value
        assert built.metadata_filter.value == value  # type: ignore[union-attr]

    # Scientific-notation float round-trips without breaking FLOAT grammar.
    sci_plan = build_plan(parse(search_sql("q", "docs", filters={"eps": 1e-5})))
    assert sci_plan.metadata_filter.value == pytest.approx(1e-5)  # type: ignore[union-attr]

    # Non-finite floats and bool k/window are rejected.
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ToolError, match="finite"):
            search_sql("q", "docs", filters={"x": bad})
    with pytest.raises(ToolError, match="integer"):
        search_sql("q", "docs", k=True)  # type: ignore[arg-type]
    with pytest.raises(ToolError, match="integer"):
        search_sql("q", "docs", window=False)  # type: ignore[arg-type]


def test_mcp_read_only_and_ignore_enforcement(tmp_path: Path) -> None:
    _write_docs(tmp_path)
    (tmp_path / ".env").write_text("SECRET=123", encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".env\nprivate.md\n", encoding="utf-8")
    (tmp_path / "private.md").write_text("top secret", encoding="utf-8")

    # Normal server enforces ignore rules even for literal paths and forbids
    # respect_gitignore = false.
    engine = Engine(base_dir=tmp_path)
    server = build_server(engine)
    for bad_sql in (
        "INGEST FROM '.env' INTO kb",
        "INGEST FROM 'private.md' INTO kb",
        "INGEST FROM 'docs/*.md' INTO kb WITH (respect_gitignore = false)",
    ):
        res = _call(server, bad_sql)
        assert res.is_error and "MCP" in _text(res)

    # Read-only server allows reads / plain EXPLAIN but blocks writes and EXPLAIN ANALYZE writes.
    assert not _call(server, "INGEST FROM 'docs/*.md' INTO kb").is_error
    ro = build_server(engine, read_only=True)
    assert not _call(ro, "SELECT source FROM kb LIMIT 1").is_error
    assert not _call(ro, "EXPLAIN DELETE FROM kb").is_error
    for write_sql in (
        "INGEST FROM 'docs/*.md' INTO kb",
        "DELETE FROM kb",
        "DROP COLLECTION kb",
        "EXPLAIN ANALYZE DELETE FROM kb",
    ):
        res = _call(ro, write_sql)
        assert res.is_error and "read-only" in _text(res)


def test_cli_read_only_requires_mcp(capsys: pytest.CaptureFixture[str]) -> None:
    from ragsql.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--read-only"])
    assert exc.value.code == 2
    assert "--read-only needs the 'mcp' mode" in capsys.readouterr().err


def test_list_collections_tool(tmp_path: Path) -> None:
    import json

    _write_docs(tmp_path)
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM 'docs/*.md' INTO kb")
    listed = json.loads(_text(_tool(build_server(engine), "list_collections", {})))
    assert listed == [{"collection": "kb", "chunks": 2}]


def test_stdio_watch_indexes_the_folder_and_follows_an_edit(tmp_path: Path) -> None:
    import json
    import os
    import time

    _write_docs(tmp_path)
    (tmp_path / "docs" / ".gitignore").write_text("private.md\n", encoding="utf-8")
    (tmp_path / "docs" / "private.md").write_text("비밀 재택근무 메모", encoding="utf-8")
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "ragsql.cli",
            "mcp",
            "--watch",
            str(tmp_path / "docs"),
            "--poll-interval",
            "0.1",
        ],
        cwd=str(tmp_path),
    )

    async def wait_for(client, predicate) -> list[dict]:  # type: ignore[no-untyped-def]
        deadline = time.monotonic() + 20
        while True:
            got = await client.call_tool("search", {"query": "재택근무", "mode": "keyword"})
            rows = json.loads(_text(got)) if not got.is_error else []
            rows = [r for r in rows if r["score"] > 0]  # KEYWORD MATCH also lists 0-score rows
            if predicate(rows) or time.monotonic() > deadline:
                return rows
            await asyncio.sleep(0.1)

    async def run() -> tuple[list[dict], list[dict], list[dict]]:
        async with Client(params) as client:
            first = await wait_for(client, lambda rows: bool(rows))
            listed = json.loads(_text(await client.call_tool("list_collections", {})))
            edited = tmp_path / "docs" / "leave.md"
            edited.write_text("연차 규정 개정: 재택근무 중 연차 사용 가능", encoding="utf-8")
            stamp = time.time_ns() + 2_000_000_000
            os.utime(edited, ns=(stamp, stamp))
            second = await wait_for(client, lambda rows: len(rows) == 2)
            return first, second, listed

    first, second, listed = asyncio.run(run())
    assert [r["source"] for r in first] == ["remote.md"]  # private.md is gitignored
    assert sorted(r["source"] for r in second) == ["leave.md", "remote.md"]
    assert listed == [{"collection": "files", "chunks": 2}]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--watch", "."], "needs the 'mcp' mode"),
        (["mcp", "--watch", "missing-dir"], "is not a directory"),
        (["mcp", "--watch", ".", "--poll-interval", "0"], "--poll-interval must be > 0"),
    ],
)
def test_watch_argument_guards(
    args: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from ragsql.cli import main

    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
