"""`ragsql ui` (#84): score breakdown, the JSON API, the write guard and the HTTP server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http import HTTPStatus
from pathlib import Path

import pytest

from ragsql import Engine, QueryResult
from ragsql.cli import main
from ragsql.demo import CATEGORIES, DOCS_DIR
from ragsql.ui import API_HEADER, UIApp, make_server

HYBRID = (
    "SELECT chunk_id, source, SCORE() AS score FROM h "
    "WHERE content HYBRID MATCH '금요일 배포' (vector_weight = 0.6, bm25_weight = 0.4{fusion}) "
    "LIMIT 10 RERANK TOP 3"
)


@pytest.fixture(scope="module")
def engine() -> Engine:
    eng = Engine(base_dir=DOCS_DIR)
    for category in CATEGORIES:
        eng.execute(f"INGEST FROM '{category}/*.md' INTO h WITH METADATA (category = '{category}')")
    return eng


def _rows(result: object) -> QueryResult:
    assert isinstance(result, QueryResult)
    return result


# --- Engine.execute(debug=True) -------------------------------------------------------------


def test_debug_adds_details_without_changing_rows(engine: Engine) -> None:
    sql = HYBRID.format(fusion="")
    plain = _rows(engine.execute(sql, optimize=False))
    debug = _rows(engine.execute(sql, optimize=False, debug=True))
    assert plain.score_details is None
    assert debug.rows == plain.rows
    assert debug.score_details is not None and len(debug.score_details) == len(debug.rows)
    for rank, (row, d) in enumerate(zip(debug.rows, debug.score_details, strict=True), 1):
        assert d.chunk_id == row["chunk_id"] and d.final_rank == rank
        assert d.final_score == pytest.approx(row["score"])
        assert d.vector_score is not None and d.bm25_score is not None
        assert d.retrieval_rank is not None and d.retrieval_score is not None


def test_debug_components_match_the_single_searches(engine: Engine) -> None:
    debug = _rows(engine.execute(HYBRID.format(fusion=""), optimize=False, debug=True))
    vec = _rows(
        engine.execute(
            "SELECT chunk_id, SCORE() AS s FROM h WHERE content SIMILAR TO '금요일 배포'"
        )
    )
    bm25 = _rows(
        engine.execute(
            "SELECT chunk_id, SCORE() AS s FROM h WHERE content KEYWORD MATCH '금요일 배포'"
        )
    )
    vec_by_id = {r["chunk_id"]: r["s"] for r in vec.rows}
    bm25_by_id = {r["chunk_id"]: r["s"] for r in bm25.rows}
    assert debug.score_details is not None
    for d in debug.score_details:
        assert d.vector_score == pytest.approx(vec_by_id[d.chunk_id])
        assert d.bm25_score == pytest.approx(bm25_by_id[d.chunk_id])


def test_retrieval_rank_is_the_rank_before_rerank(engine: Engine) -> None:
    sql = HYBRID.format(fusion="").replace(" RERANK TOP 3", "")
    first_stage = [r["chunk_id"] for r in _rows(engine.execute(sql, optimize=False)).rows]
    debug = _rows(engine.execute(HYBRID.format(fusion=""), optimize=False, debug=True))
    assert debug.score_details is not None
    for d in debug.score_details:
        assert d.retrieval_rank == first_stage.index(d.chunk_id) + 1


@pytest.mark.parametrize(
    ("predicate", "has_vec", "has_bm25"),
    [("SIMILAR TO", True, False), ("KEYWORD MATCH", False, True)],
)
def test_debug_components_follow_the_search_kind(
    engine: Engine, predicate: str, has_vec: bool, has_bm25: bool
) -> None:
    result = _rows(
        engine.execute(
            f"SELECT chunk_id FROM h WHERE content {predicate} '배포' LIMIT 3", debug=True
        )
    )
    assert result.score_details is not None
    for d in result.score_details:
        assert (d.vector_score is not None) is has_vec
        assert (d.bm25_score is not None) is has_bm25


def test_debug_is_ignored_without_a_search(engine: Engine) -> None:
    result = _rows(engine.execute("SELECT chunk_id FROM h LIMIT 2", debug=True))
    assert result.score_details is None


# --- UIApp: routing, API, write guard ---------------------------------------------------------


def _call(app: UIApp, method: str, path: str, body: object = None, header: bool = True):  # type: ignore[no-untyped-def]
    headers = {API_HEADER.lower(): "1"} if header else {}
    raw = json.dumps(body).encode() if body is not None else b""
    status, ctype, payload = app.handle(method, path, headers, raw)
    return status, (json.loads(payload) if ctype == "application/json" else payload.decode())


def test_the_page_loads_without_the_header(engine: Engine) -> None:
    status, page = _call(UIApp(engine), "GET", "/", header=False)
    assert status == HTTPStatus.OK and "<title>RAGSQL UI</title>" in page and "/api/run" in page


def test_api_needs_the_header(engine: Engine) -> None:
    status, body = _call(UIApp(engine), "GET", "/api/info", header=False)
    assert status == HTTPStatus.FORBIDDEN and API_HEADER in body["error"]


def test_info_lists_collections_and_metadata_keys(engine: Engine) -> None:
    status, body = _call(UIApp(engine), "GET", "/api/info")
    assert status == HTTPStatus.OK and body["allow_writes"] is False
    assert {"name": "h", "chunks": 18, "metadata_keys": ["category"]} in body["collections"]


def test_run_returns_rows_details_and_terms(engine: Engine) -> None:
    status, body = _call(UIApp(engine), "POST", "/api/run", {"sql": HYBRID.format(fusion="")})
    assert status == HTTPStatus.OK and body["type"] == "rows"
    assert body["rows"][0]["source"] == "engineering/deployment.md"
    assert len(body["score_details"]) == len(body["rows"])
    assert set(body["terms"]) >= {"금요일", "배포"}
    assert body["elapsed_ms"] >= 0


def test_explain_analyze_returns_the_pipeline(engine: Engine) -> None:
    sql = "EXPLAIN ANALYZE " + HYBRID.format(fusion="")
    status, body = _call(UIApp(engine), "POST", "/api/run", {"sql": sql})
    assert status == HTTPStatus.OK and body["type"] == "explain" and body["analyze"]
    names = [s["name"] for s in body["steps"]]
    assert "BackendRetrieval" in names
    assert body["backend_path"] and body["result"]["type"] == "rows"


def test_compare_reports_rank_changes(engine: Engine) -> None:
    left, right = HYBRID.format(fusion=""), HYBRID.format(fusion=", fusion = 'rrf', rrf_k = 60")
    status, body = _call(UIApp(engine), "POST", "/api/compare", {"left": left, "right": right})
    assert status == HTTPStatus.OK
    assert body["left"]["type"] == body["right"]["type"] == "rows"
    ids = {r["chunk_id"] for r in body["left"]["rows"]} | {
        r["chunk_id"] for r in body["right"]["rows"]
    }
    assert set(body["ranks"]) == ids
    top = body["left"]["rows"][0]["chunk_id"]
    assert body["ranks"][top]["left"] == 1
    # The fusion differs, so the fused scores differ even where the order agrees.
    assert body["left"]["score_details"][0]["retrieval_score"] != pytest.approx(
        body["right"]["score_details"][0]["retrieval_score"]
    )


@pytest.mark.parametrize(
    "sql",
    [
        "INGEST FROM 'hr/*.md' INTO h",
        "DELETE FROM h WHERE category = 'hr'",
        "DROP COLLECTION h",
        "CREATE VECTOR INDEX ON h",
        "EXPLAIN ANALYZE DELETE FROM h WHERE category = 'hr'",
    ],
)
def test_writes_are_refused_by_default(engine: Engine, sql: str) -> None:
    status, body = _call(UIApp(engine), "POST", "/api/run", {"sql": sql})
    assert status == HTTPStatus.FORBIDDEN and "--allow-writes" in body["error"]
    assert _call(UIApp(engine), "GET", "/api/info")[1]["collections"][0]["chunks"] == 18


def test_a_plain_explain_of_a_write_is_only_a_preview(engine: Engine) -> None:
    status, body = _call(UIApp(engine), "POST", "/api/run", {"sql": "EXPLAIN DELETE FROM h"})
    assert status == HTTPStatus.OK and body["type"] == "explain"


def test_writes_run_with_allow_writes(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("문서", encoding="utf-8")
    app = UIApp(Engine(base_dir=tmp_path), allow_writes=True)
    status, body = _call(app, "POST", "/api/run", {"sql": "INGEST FROM 'a.md' INTO kb"})
    assert status == HTTPStatus.OK and body["type"] == "text" and "Ingested 1 chunk" in body["text"]


@pytest.mark.parametrize(
    ("path", "body", "status"),
    [
        ("/api/run", {"sql": "SELEC nothing"}, HTTPStatus.BAD_REQUEST),
        ("/api/run", {"sql": "SELECT * FROM missing LIMIT 1"}, HTTPStatus.BAD_REQUEST),
        ("/api/run", {"sql": ""}, HTTPStatus.BAD_REQUEST),
        ("/api/run", [1, 2], HTTPStatus.BAD_REQUEST),
        ("/api/nope", {}, HTTPStatus.NOT_FOUND),
    ],
)
def test_errors_are_json(engine: Engine, path: str, body: object, status: HTTPStatus) -> None:
    got, payload = _call(UIApp(engine), "POST", path, body)
    assert got == status and payload["error"]


def test_invalid_json_is_rejected(engine: Engine) -> None:
    status, _, payload = UIApp(engine).handle(
        "POST", "/api/run", {API_HEADER.lower(): "1"}, b"{not json"
    )
    assert status == HTTPStatus.BAD_REQUEST and b"invalid JSON" in payload


# --- The HTTP server ---------------------------------------------------------------------------


def test_server_binds_localhost_and_checks_the_host(engine: Engine) -> None:
    server = make_server(UIApp(engine), port=0)
    host, port = server.server_address[:2]
    assert host == "127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/") as resp:
            assert resp.status == 200 and b"RAGSQL UI" in resp.read()
        req = urllib.request.Request(
            base + "/api/run",
            data=json.dumps({"sql": HYBRID.format(fusion="")}).encode(),
            headers={API_HEADER: "1", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            assert json.loads(resp.read())["type"] == "rows"
        local = urllib.request.Request(
            base + "/api/info", headers={API_HEADER: "1", "Host": f"LOCALHOST:{port}"}
        )
        with urllib.request.urlopen(local) as resp:
            assert resp.status == HTTPStatus.OK
        rebound = urllib.request.Request(
            base + "/api/info", headers={API_HEADER: "1", "Host": f"attacker.example:{port}"}
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(rebound)
        assert exc.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--allow-writes"], "need the 'ui' mode"),
        (["ui", "-c", "SHOW COLLECTIONS;"], "ui takes no"),
        (["ui", "--port", "70000"], "--port must be"),
    ],
)
def test_ui_argument_guards(
    args: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_server_content_length_and_header_guards(engine: Engine) -> None:
    import io

    from ragsql.ui import MAX_BODY_BYTES

    server = make_server(UIApp(engine), port=0)
    _, port = server.server_address[:2]
    try:

        def send_raw(method: str, path: str, headers: dict[str, str]) -> bytes:
            raw_headers = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
            req = f"{method} {path} HTTP/1.1\r\n{raw_headers}\r\n".encode("ascii")
            out = io.BytesIO()
            handler = server.RequestHandlerClass.__new__(server.RequestHandlerClass)
            handler.server = server
            handler.client_address = ("127.0.0.1", 12345)
            handler.rfile = io.BytesIO(req)
            handler.wfile = out
            handler.handle_one_request()
            return out.getvalue()

        # Missing CSRF header is rejected before reading Content-Length.
        no_hdr = send_raw(
            "POST",
            "/api/run",
            {"Host": f"127.0.0.1:{port}", "Content-Length": str(MAX_BODY_BYTES + 100)},
        )
        assert no_hdr.startswith(b"HTTP/1.0 403 ")

        # Negative and non-integer Content-Length return 400.
        for bad_len in ("-1", "abc"):
            resp = send_raw(
                "POST",
                "/api/run",
                {"Host": f"127.0.0.1:{port}", API_HEADER: "1", "Content-Length": bad_len},
            )
            assert resp.startswith(b"HTTP/1.0 400 ")

        # Oversized Content-Length returns 413 without allocating the body.
        too_big = send_raw(
            "POST",
            "/api/run",
            {
                "Host": f"127.0.0.1:{port}",
                API_HEADER: "1",
                "Content-Length": str(MAX_BODY_BYTES + 1),
            },
        )
        assert too_big.startswith(b"HTTP/1.0 413 ")
    finally:
        server.server_close()


def test_a_busy_port_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    blocker = make_server(UIApp(Engine()), port=0)
    try:
        port = blocker.server_address[1]
        err = __import__("io").StringIO()
        assert main(["ui", "--no-browser", "--port", str(port)], err=err) == 1
        assert "cannot listen" in err.getvalue()
    finally:
        blocker.server_close()


def test_metadata_is_returned_as_json_object(engine: Engine) -> None:
    status, body = _call(
        UIApp(engine),
        "POST",
        "/api/run",
        {"sql": "SELECT metadata FROM h WHERE category = 'hr' LIMIT 1"},
    )
    assert status == HTTPStatus.OK
    assert body["rows"][0]["metadata"]["category"] == "hr"


def test_compare_with_no_stable_row_identity_does_not_report_moves(engine: Engine) -> None:
    app = UIApp(engine)
    result = app.compare("SELECT source FROM h LIMIT 3", "SELECT chunk_id FROM h LIMIT 3")
    assert result["ranks"] == {}


@pytest.mark.parametrize("port", [80, 443, 8765])
def test_default_port_host_forms(port: int) -> None:
    from ragsql.ui import _allowed_hosts

    hosts = _allowed_hosts(port)
    assert f"localhost:{port}" in hosts
    assert ("localhost" in hosts) == (port in (80, 443))
