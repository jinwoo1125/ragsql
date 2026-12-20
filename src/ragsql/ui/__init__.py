"""`ragsql ui`: a local web page for running and comparing queries and reading EXPLAIN (#84).

Standard library only: `http.server` plus one static HTML file shipped in the package.
The server binds to 127.0.0.1, accepts API calls only with a custom header and a localhost
`Host` (so other web pages and DNS rebinding cannot drive it), and refuses statements that
change data unless started with `--allow-writes`.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ragsql import __version__
from ragsql.engine import (
    AskResult,
    Engine,
    ExecutionResult,
    ExplainResult,
    QueryResult,
)
from ragsql.parser import parse
from ragsql.planner import (
    DeletePlan,
    DropCollectionPlan,
    ExplainPlan,
    IngestPlan,
    Plan,
    SelectPlan,
    VectorIndexPlan,
    build_plan,
)

INDEX_HTML = Path(__file__).parent / "index.html"
API_HEADER = "X-Ragsql-Ui"
MAX_BODY_BYTES = 1_048_576  # 1 MiB
_WRITES = (IngestPlan, DeletePlan, DropCollectionPlan, VectorIndexPlan)


class ApiError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


def is_write(plan: Plan) -> bool:
    """Statements that change the database. `EXPLAIN` without ANALYZE only previews them."""
    if isinstance(plan, ExplainPlan):
        return plan.analyze and isinstance(plan.plan, _WRITES)
    return isinstance(plan, _WRITES)


def _search_terms(plan: Plan) -> list[str]:
    """The query's tokens, for highlighting (the same tokenizer BM25 uses)."""
    from ragsql.backends.duckdb import _tokenize

    inner = plan.plan if isinstance(plan, ExplainPlan) else plan
    context = getattr(inner, "context", None)  # ASK ... WITH CONTEXT (SELECT ...)
    select = context if isinstance(context, SelectPlan) else inner
    if isinstance(select, SelectPlan) and select.search is not None:
        return sorted(set(_tokenize(select.search.query)), key=len, reverse=True)
    return []


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    return str(value)


def result_json(result: ExecutionResult) -> dict[str, Any]:
    """A JSON-ready view of any execution result."""
    from ragsql.cli import format_result

    if isinstance(result, QueryResult):
        return {
            "type": "rows",
            "columns": list(result.columns),
            "rows": [{k: _json_value(v) for k, v in row.items()} for row in result.rows],
            "score_details": (
                [asdict(d) for d in result.score_details]
                if result.score_details is not None
                else None
            ),
            "cache_hit": result.cache_hit,
            "rerank_skipped": result.rerank_skipped,
        }
    if isinstance(result, ExplainResult):
        return {
            "type": "explain",
            "analyze": result.analyze,
            "optimized": result.optimized,
            "applied_rules": list(result.applied_rules),
            "backend_sql": result.backend_sql,
            "backend_path": result.backend_path,
            "total_ms": result.total_ms,
            "steps": [asdict(step) for step in result.steps],
            "result": result_json(result.result) if result.result is not None else None,
        }
    if isinstance(result, AskResult):
        answer = {
            "type": "answer",
            "question": result.question,
            "answer": result.answer,
            "model": result.model,
            "citations": [asdict(c) for c in result.citations],
            "cache_hit": result.cache_hit,
        }
        if result.abstain_below is not None:
            answer.update(
                abstained=result.abstained,
                context_confidence=result.context_confidence,
                abstain_below=result.abstain_below,
            )
        return answer
    return {"type": "text", "text": format_result(result, truncate=False)}


class UIApp:
    """The page and its JSON API; transport-free so tests can call `handle` directly."""

    def __init__(self, engine: Engine, *, allow_writes: bool = False) -> None:
        self.engine = engine
        self.allow_writes = allow_writes
        self.lock = threading.Lock()  # one DuckDB connection: one statement at a time

    def run(self, sql: str) -> dict[str, Any]:
        from ragsql.cli import EXPECTED_ERRORS

        if not isinstance(sql, str) or not sql.strip():
            raise ApiError(HTTPStatus.BAD_REQUEST, "sql must be a non-empty string")
        try:
            plan = build_plan(parse(sql), optimize=self.engine.optimize)
            if is_write(plan) and not self.allow_writes:
                raise ApiError(
                    HTTPStatus.FORBIDDEN,
                    "this statement changes data; start the UI with --allow-writes to run it",
                )
            with self.lock:
                # A debugger should show the whole pipeline, not a semantic cache hit.
                self.engine.clear_semantic_cache()
                t0 = time.perf_counter()
                result = self.engine.execute(sql, debug=True)
                debug_ms = float(getattr(self.engine, "_last_debug_ms", 0.0))
                elapsed = max(0.0, (time.perf_counter() - t0) * 1000.0 - debug_ms)
        except ApiError:
            raise
        except EXPECTED_ERRORS as exc:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"{type(exc).__name__}: {exc}") from exc
        return {
            **result_json(result),
            "elapsed_ms": elapsed,
            "debug_ms": debug_ms,
            "terms": _search_terms(plan),
        }

    def compare(self, left: str, right: str) -> dict[str, Any]:
        a, b = self.run(left), self.run(right)
        moves: dict[str, dict[str, int | None]] = {}
        if a["type"] == b["type"] == "rows":
            ranks_a = _ranks(a)
            ranks_b = _ranks(b)
            if (ranks_a or "chunk_id" in a["columns"]) and (ranks_b or "chunk_id" in b["columns"]):
                moves = {
                    chunk_id: {"left": ranks_a.get(chunk_id), "right": ranks_b.get(chunk_id)}
                    for chunk_id in ranks_a.keys() | ranks_b.keys()
                }
        return {"left": a, "right": b, "ranks": moves}

    def info(self) -> dict[str, Any]:
        with self.lock:
            collections = self.engine.backend.show_collections()
            keys = getattr(self.engine.backend, "metadata_keys", None)
            listed = [
                {
                    "name": c.name,
                    "chunks": c.chunk_count,
                    "metadata_keys": keys(c.name) if keys else [],
                }
                for c in collections
            ]
        return {"version": __version__, "allow_writes": self.allow_writes, "collections": listed}

    def handle(
        self, method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[HTTPStatus, str, bytes]:
        """Route one request: (status, content type, body)."""
        try:
            if method == "GET" and path in ("/", "/index.html"):
                return HTTPStatus.OK, "text/html; charset=utf-8", INDEX_HTML.read_bytes()
            if not path.startswith("/api/"):
                raise ApiError(HTTPStatus.NOT_FOUND, f"no such page: {path}")
            if headers.get(API_HEADER.lower()) != "1":
                raise ApiError(HTTPStatus.FORBIDDEN, f"API calls need the {API_HEADER} header")
            if method == "GET" and path == "/api/info":
                payload = self.info()
            elif method == "POST" and path in ("/api/run", "/api/compare"):
                try:
                    data = json.loads(body or b"{}")
                except json.JSONDecodeError as exc:
                    raise ApiError(HTTPStatus.BAD_REQUEST, f"invalid JSON: {exc}") from exc
                if not isinstance(data, dict):
                    raise ApiError(HTTPStatus.BAD_REQUEST, "expected a JSON object")
                if path == "/api/run":
                    payload = self.run(data.get("sql", ""))
                else:
                    payload = self.compare(data.get("left", ""), data.get("right", ""))
            else:
                raise ApiError(HTTPStatus.NOT_FOUND, f"no such endpoint: {method} {path}")
            return HTTPStatus.OK, "application/json", _dumps(payload)
        except ApiError as exc:
            return exc.status, "application/json", _dumps({"error": str(exc)})


def _ranks(result: dict[str, Any]) -> dict[str, int]:
    details = result.get("score_details") or []
    if details:
        return {d["chunk_id"]: d["final_rank"] for d in details}
    rows = result.get("rows") or []
    return {str(r["chunk_id"]): i for i, r in enumerate(rows, 1) if "chunk_id" in r}


def _dumps(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _allowed_hosts(port: int) -> set[str]:
    hosts = {"127.0.0.1", "localhost", "[::1]"}
    explicit = {f"{host}:{port}" for host in hosts}
    return explicit | hosts if port in (80, 443) else explicit


class _UIServer(ThreadingHTTPServer):
    """Refuses a port another process is already listening on, on every OS.

    `HTTPServer` sets SO_REUSEADDR. On Windows that option lets a second socket bind a port
    already in use, so a busy port would not be reported: take the port exclusively there.
    """

    allow_reuse_address = sys.platform != "win32"

    def server_bind(self) -> None:
        if sys.platform == "win32":  # pragma: no cover - Windows only
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(app: UIApp, port: int = 8765) -> ThreadingHTTPServer:
    """An HTTP server on 127.0.0.1 serving `app` (port 0 picks a free port)."""

    class Handler(BaseHTTPRequestHandler):
        server_version = f"ragsql-ui/{__version__}"

        def _serve(self, method: str) -> None:
            bound = self.server.server_address[1]
            path = self.path.split("?")[0]
            headers = {k.lower(): v for k, v in self.headers.items()}
            if headers.get("host", "").lower() not in _allowed_hosts(bound):
                status, ctype, body = (
                    HTTPStatus.FORBIDDEN,
                    "application/json",
                    _dumps({"error": "unexpected Host header"}),
                )
            elif path.startswith("/api/") and headers.get(API_HEADER.lower()) != "1":
                status, ctype, body = (
                    HTTPStatus.FORBIDDEN,
                    "application/json",
                    _dumps({"error": f"API calls need the {API_HEADER} header"}),
                )
            else:
                raw_len = headers.get("content-length")
                try:
                    length = int(raw_len) if raw_len is not None and raw_len != "" else 0
                except ValueError:
                    status, ctype, body = (
                        HTTPStatus.BAD_REQUEST,
                        "application/json",
                        _dumps({"error": "invalid Content-Length header"}),
                    )
                else:
                    if length < 0:
                        status, ctype, body = (
                            HTTPStatus.BAD_REQUEST,
                            "application/json",
                            _dumps({"error": "invalid Content-Length header"}),
                        )
                    elif length > MAX_BODY_BYTES:
                        status, ctype, body = (
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            "application/json",
                            _dumps({"error": f"request body exceeds {MAX_BODY_BYTES} bytes"}),
                        )
                    else:
                        raw = self.rfile.read(length) if length else b""
                        status, ctype, body = app.handle(method, path, headers, raw)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            self._serve("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._serve("POST")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass  # quiet: the terminal shows only the URL

    return _UIServer(("127.0.0.1", port), Handler)
