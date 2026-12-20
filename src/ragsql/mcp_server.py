"""Local stdio MCP server exposing RAGSQL to AI agents (Claude Code, Antigravity)."""

from __future__ import annotations

import glob
import json
import math
import os
import re
import threading
from decimal import Decimal
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ragsql.cli import EXPECTED_ERRORS, format_result
from ragsql.engine import CollectionsResult, Engine, QueryResult
from ragsql.ignore import IgnoreRules
from ragsql.parser import parse, quote_sql_string
from ragsql.planner import (
    DeletePlan,
    DropCollectionPlan,
    ExplainPlan,
    IngestPlan,
    VectorIndexPlan,
    build_plan,
)

EXECUTE_DESCRIPTION = """\
Execute one RAGSQL statement against the local RAG knowledge base and return the result as text.

RAGSQL is SQL extended for retrieval-augmented generation. One statement per call:

- INGEST FROM '<glob>' INTO <collection> [CHUNK BY (size = 500, overlap = 50,
  strategy = 'markdown', prefix = 'title' | 'path')]
  [WITH METADATA (key = 'value', ...)] [WITH (respect_gitignore = false)] [SYNC]
  Paths resolve against the server's working directory and must stay inside it
  (absolute paths, '..' and symlinks leading outside it are rejected).
  Formats: .md/.txt (and any UTF-8 text), .html, .jsonl (one record = "text"/"content" field),
  .pdf (needs the 'pdf' extra), .docx/.pptx/.xlsx, and source code (chunked by
  definitions). Wildcard patterns skip .gitignore'd files (SYNC keeps already-stored
  ones); unreadable files are skipped and reported. Loader metadata (page, heading,
  slide, sheet, language, symbol) is filterable.
- SELECT <columns | *> FROM <collection> [WHERE <filters> AND <search>] [ORDER BY <col> [DESC]]
  [LIMIT n] [RERANK TOP k] [EXPAND WINDOW w]
  Columns: chunk_id, doc_id, source, content, SCORE() [AS alias], or any metadata key.
  Search predicate (at most one, AND-combined with filters):
    content SIMILAR TO '<text>'       vector search
    content KEYWORD MATCH '<text>'    BM25 keyword search
    content HYBRID MATCH '<text>' [(vector_weight = 0.7, bm25_weight = 0.3)]
        options also: fusion = 'weighted' (min-max, default) | 'rrf', rrf_k = 60 (rrf only)
  Filters on metadata keys: =, !=, <, <=, >, >=, IN (...), IS [NOT] NULL, [NOT] LIKE,
  AND, OR, NOT, parentheses. LIKE: % = any run, _ = one character, backslash escapes;
  case-sensitive, strings only. A missing key fails every filter except IS NULL
  (NOT (...) negates the whole filter, so NOT (k = 'v') includes rows without k).
  RERANK requires a search predicate, and LIMIT (if given) must be >= TOP.
  EXPAND WINDOW w (w >= 1) widens each final hit to the w chunks before and after it in
  its document; overlapping or adjacent spans merge into one row that keeps the best-ranked
  hit's chunk_id/score and joins the span's content in document order.
- ASK '<question>' WITH CONTEXT (<SELECT ...>) [WITH CITATIONS]
- EXPLAIN [ANALYZE] <statement>   show the optimized plan and per-step timings
- SHOW COLLECTIONS
- DROP COLLECTION <collection>    permanently deletes the collection
- INGEST ... SYNC also removes chunks of files under the same pattern that were deleted
  from disk (other patterns' documents are untouched; 0 matching files is still an error)
- DELETE FROM <collection> [WHERE <metadata filters>]
  deletes matching chunks (all chunks without WHERE; search predicates are not allowed)
- CREATE VECTOR INDEX ON <collection> / DROP VECTOR INDEX ON <collection>
  turn an approximate HNSW index on or off: SIMILAR TO ... LIMIT gets much faster on large
  collections but may miss a few of the exact top rows; with a metadata filter the backend
  picks over-fetch, filtered HNSW or exact search from the filter's estimated selectivity

Strings use single quotes (escape a quote as ''). Example:
SELECT source, content, SCORE() AS score FROM docs
WHERE content HYBRID MATCH 'vacation carryover' LIMIT 10 RERANK TOP 3
"""


SEARCH_DESCRIPTION = """\
Search a collection and return the best chunks as JSON: a list of
{"chunk_id", "source", "score", "content"}, best first.

mode: "hybrid" (vector + BM25 keywords, default), "vector" (meaning) or "keyword" (BM25).
filters: optional metadata equality filters, e.g. {"category": "hr"}; all must hold.
window: also return up to this many neighbouring chunks of the same file around each hit,
merged into its content (0 = just the hit).
collection: defaults to the watched folder's collection when the server runs with --watch.
"""

LIST_DESCRIPTION = 'List the collections in the knowledge base as JSON: [{"collection", "chunks"}].'

_MODES = {"hybrid": "HYBRID MATCH", "vector": "SIMILAR TO", "keyword": "KEYWORD MATCH"}
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_WRITE_PLANS = (IngestPlan, DeletePlan, DropCollectionPlan, VectorIndexPlan)


def _format_float_literal(value: float) -> str:
    if not math.isfinite(value):
        raise ToolError(f"filter float values must be finite, got {value!r}")
    text = format(Decimal(str(value)), "f")
    if "." not in text:
        text += ".0"
    elif text.endswith("."):
        text += "0"
    return text


def _literal(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ToolError(f"filter values must be strings or numbers, got {value!r}")
    if isinstance(value, str):
        return quote_sql_string(value)
    if isinstance(value, float):
        return _format_float_literal(value)
    return repr(value)


def search_sql(
    query: str,
    collection: str,
    *,
    k: int = 5,
    mode: str = "hybrid",
    filters: dict[str, object] | None = None,
    window: int = 0,
) -> str:
    """The RAGSQL `SELECT` the `search` tool runs (tests compare against it)."""
    if mode not in _MODES:
        raise ToolError(f"mode must be one of {sorted(_MODES)}, got {mode!r}")
    if type(k) is not int or not 1 <= k <= 100:
        raise ToolError(f"k must be an integer between 1 and 100, got {k!r}")
    if type(window) is not int or not 0 <= window <= 10:
        raise ToolError(f"window must be an integer between 0 and 10, got {window!r}")
    if not _KEY.match(collection):
        raise ToolError(f"invalid collection name {collection!r}")
    where = []
    for key, value in (filters or {}).items():
        if not _KEY.match(key):
            raise ToolError(f"invalid filter key {key!r}")
        where.append(f"{key} = {_literal(value)}")
    where.append(f"content {_MODES[mode]} {_literal(query)}")
    sql = (
        f"SELECT chunk_id, source, SCORE() AS score, content FROM {collection} "
        f"WHERE {' AND '.join(where)} LIMIT {k}"
    )
    return sql + (f" EXPAND WINDOW {window}" if window else "")


def _check_mcp_policy(engine: Engine, sql: str, *, read_only: bool) -> None:
    """Enforce read-only mode and ignore rules on MCP `execute` statements."""
    plan = build_plan(parse(sql), optimize=engine.optimize)
    is_write = (
        (plan.analyze and isinstance(plan.plan, _WRITE_PLANS))
        if isinstance(plan, ExplainPlan)
        else isinstance(plan, _WRITE_PLANS)
    )
    if read_only and is_write:
        raise ToolError(
            "this MCP server is read-only; restart without --read-only to run write statements"
        )
    inner = plan.plan if isinstance(plan, ExplainPlan) else plan
    if isinstance(inner, IngestPlan) and (not isinstance(plan, ExplainPlan) or plan.analyze):
        if not inner.respect_gitignore:
            raise ToolError("respect_gitignore = false is not allowed over MCP")
        if not glob.has_magic(inner.source):
            root = (engine.base_dir or Path.cwd()).resolve()
            raw = inner.source if Path(inner.source).is_absolute() else str(root / inner.source)
            rules = IgnoreRules(root)
            for candidate in (Path(os.path.normpath(raw)), Path(raw).resolve()):
                if candidate.is_relative_to(root):
                    rel = candidate.relative_to(root).as_posix()
                    if rel != "." and rules.is_path_ignored(rel):
                        raise ToolError(
                            f"Path {inner.source!r} is ignored by .gitignore or the default "
                            "ignore list and cannot be ingested over MCP"
                        )


def build_server(
    engine: Engine,
    *,
    default_collection: str | None = None,
    lock: threading.Lock | None = None,
    read_only: bool = False,
) -> MCPServer:
    """Create the MCP server: `search`, `list_collections` and the general `execute` tool.

    Pass the folder watcher's `lock` so its ingests and the tools never use DuckDB at once.
    """
    server = MCPServer("ragsql")
    lock = lock or threading.Lock()  # sync tools run on worker threads; DuckDB needs it

    def run(sql: str):  # noqa: ANN202
        try:
            with lock:
                return engine.execute(sql)
        except EXPECTED_ERRORS as exc:
            # Surface the message so the agent can read it and fix its query.
            raise ToolError(str(exc)) from exc

    @server.tool(description=SEARCH_DESCRIPTION)
    def search(
        query: str,
        k: int = 5,
        mode: Literal["hybrid", "vector", "keyword"] = "hybrid",
        filters: dict[str, str | int | float] | None = None,
        window: int = 0,
        collection: str | None = None,
    ) -> str:
        target = collection or default_collection
        if not target:
            raise ToolError("collection is required (no folder is being watched)")
        result = run(search_sql(query, target, k=k, mode=mode, filters=filters, window=window))
        assert isinstance(result, QueryResult)
        rows = [
            {
                "chunk_id": r["chunk_id"],
                "source": r["source"],
                "score": round(float(r["score"]), 4),
                "content": r["content"],
            }
            for r in result.rows
        ]
        return json.dumps(rows, ensure_ascii=False)

    @server.tool(description=LIST_DESCRIPTION)
    def list_collections() -> str:
        result = run("SHOW COLLECTIONS")
        assert isinstance(result, CollectionsResult)
        return json.dumps(
            [{"collection": c.name, "chunks": c.chunk_count} for c in result.collections]
        )

    @server.tool(description=EXECUTE_DESCRIPTION)
    def execute(sql: str) -> str:
        try:
            _check_mcp_policy(engine, sql, read_only=read_only)
        except EXPECTED_ERRORS as exc:
            raise ToolError(str(exc)) from exc
        return format_result(run(sql), truncate=False)

    return server
