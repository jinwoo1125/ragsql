"""Structure-aware chunking and path-prefix context vs EXPAND WINDOW (#80).

Compares chunkers on three corpora and reports Recall@1/3/5 and MRR@5 per query type:

- `docs`: this repository's README.md, README.ko.md and docs/spec.md at a git tag
  (real Markdown with nested headings, English and Korean). 31 hand-written queries.
- `code`: `src/ragsql/**/*.py` at the same tag. 24 queries about specific functions.
- `handbook`: a deterministic synthetic Korean handbook. Ten policies share the same
  section skeleton and near-identical bodies, so a section body alone does not say which
  policy it belongs to (the failure the issue describes). 50 "context" queries name the
  policy and section; 50 "body" queries use only a code that appears in the body.

Relevance is chunker-independent: a returned row is relevant when its text contains the
query's evidence string. A query is typed `context` when one of its words appears in the
evidence section's heading path but not in the section body, else `body`.

Chunkers go through `INGEST`'s loader (`CHUNK BY (strategy, prefix)`, #80). Markdown:
size (default), title (`prefix = 'title'`), md (`strategy = 'markdown'`: split at
headings, adjacent sibling sections packed up to the size), md+title, md+path
(`prefix = 'path'`: `[Title > Section > Sub]`). Code: code (v0.10) (top-level blocks only),
code (default since #83), code+title (file path), code+path (`[file > Class > function]`).
Prefixes are part of the stored chunk, so they are embedded and BM25 indexed.

    uv run --extra local python benchmarks/run_chunking_eval.py --provider local
    uv run python benchmarks/run_chunking_eval.py              # mock embeddings, offline
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragsql import Engine
from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.chunker import chunk_code, load_report, markdown_sections
from ragsql.providers import EmbeddingProvider, MockEmbeddingProvider

K = 5
SIZE, OVERLAP = 500, 50
ROOT = Path(__file__).resolve().parent.parent


# --- chunkers: (source, text) -> chunk texts as INGEST stores them -------------------------

Chunker = Callable[[str, str], list[str]]


def _ingest_chunker(strategy: str = "size", prefix: str = "none") -> Chunker:
    """Chunk one file through the library's loader, as `INGEST ... CHUNK BY (...)` does."""

    def chunk(source: str, text: str) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / source
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            report = load_report(
                source,
                size=SIZE,
                overlap=OVERLAP,
                base_dir=Path(tmp),
                strategy=strategy,
                prefix=prefix,
            )
        return [c.content for c in report.chunks]

    return chunk


def legacy_code_chunks(source: str, text: str) -> list[str]:
    """Code chunks before #83 (no per-language split of oversized blocks)."""
    return chunk_code(text, size=SIZE, overlap=OVERLAP)


MD_CHUNKERS: dict[str, Chunker] = {
    "size": _ingest_chunker(),
    "title": _ingest_chunker(prefix="title"),
    "md": _ingest_chunker("markdown"),
    "md+title": _ingest_chunker("markdown", "title"),
    "md+path": _ingest_chunker("markdown", "path"),
}
CODE_CHUNKERS: dict[str, Chunker] = {
    "code (v0.10)": legacy_code_chunks,
    "code": _ingest_chunker(),
    "code+title": _ingest_chunker(prefix="title"),
    "code+path": _ingest_chunker(prefix="path"),
}


# --- corpora ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Query:
    text: str
    evidence: str
    kind: str = ""  # context | body (computed for docs, given for the handbook)


def _git_show(ref: str, path: str) -> str:
    return subprocess.run(
        ["git", "show", f"{ref}:{path}"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def docs_corpus(ref: str) -> dict[str, str]:
    return {p: _git_show(ref, p) for p in ("README.md", "README.ko.md", "docs/spec.md")}


def code_corpus(ref: str) -> dict[str, str]:
    files = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", ref, "src/ragsql"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    return {p: _git_show(ref, p) for p in files if p.endswith(".py")}


DOCS_QUERIES = [
    Query("What is the file size limit for INGEST?", "each file is limited to **10 MiB**"),
    Query("How do I pass my OpenAI API key?", "Pass them via the `OPENAI_API_KEY` environment"),
    Query("How can I plug in my own reranker?", "Any object with this `rerank` method works"),
    Query("How is a .jsonl file chunked?", "Records are chunked separately, so no chunk mixes"),
    Query("Can I index an Obsidian vault with the MCP server in Cursor?", "an Obsidian vault"),
    Query(
        "Why does the Antigravity config need a clone of the repository?",
        "These clients don't let you pick the working directory",
    ),
    Query(
        "Does the semantic cache hit in the cold query comparison?",
        "so the semantic cache never hits",
    ),
    Query("How many queries and chunks does the hard-negative eval use?", "28 queries over 227"),
    Query("What machine was the scale benchmark measured on?", "Apple M6 (12 cores), 24 GB RAM"),
    Query(
        "How are most RAG pipelines written today, according to the introduction?",
        "pipelines are written as",
    ),
    Query("How do I propose a new backend such as pgvector?", "propose a new optimizer rule"),
    Query("웹 UI는 어느 주소로 열리나요?", "http://127.0.0.1:8765/"),
    Query("데모에는 문서가 몇 개 들어 있나요?", "사내 규정 문서(18개, 한국어·영어)"),
    Query("라이선스 조건이 어떻게 되나요?", "출처를 표시하면 소프트웨어를 자유롭게 사용"),
    Query("MCP 서버 도구는 몇 개인가요?", "도구는 세 가지입니다"),
    Query("Claude Code에 MCP 서버를 등록하는 명령은?", "claude mcp add ragsql -- uvx"),
    Query("답변 품질 평가는 정답을 어떻게 확인하나요?", "정답 사실(gold fact)이 들어 있는지"),
    Query("벡터 인덱스를 켜면 점수와 동점 순서가 달라지나요?", "점수와 동점 순서는 같고"),
    Query("SYNC 없이 다른 패턴을 적재하면 기존 문서가 지워지나요?", "기본값은 정리하지 않음이다"),
    Query("LIKE 비교는 대소문자를 구분하나요?", "대소문자를 구분하는 이진(코드 포인트) 비교"),
    Query("LIMIT 없이 RERANK만 쓰면 후보는 몇 개인가요?", "`max(TOP * 4, 20)`"),
    Query("EXPAND WINDOW에 0을 주면 어떻게 되나요?", "`n`은 1 이상의 정수다"),
    Query(
        "DELETE의 WHERE에 HYBRID MATCH를 쓸 수 있나요?",
        "`HYBRID MATCH`가 있으면 플래너 에러다",
    ),
    Query("EXPLAIN ANALYZE는 무엇을 출력하나요?", "각 단계(Filter/Vector/BM25/Rerank/LLM)의"),
    Query("벡터 인덱스는 자동으로 켜지나요?", "명시적으로 켤 때만 쓴다(opt-in)"),
    Query("로컬 마크다운 문서 적재 시나리오의 기대 결과는?", "적재된 파일 수와 청크 수를 반환"),
    Query("설계 원칙에서 선언과 최적화는 어떻게 나뉘나요?", "*무엇을 찾을지*만 선언하고"),
    Query(
        "메타데이터 필터는 prefilter와 postfilter에서 결과가 같나요?",
        "Python(postfilter)에서 결과가 같다",
    ),
    Query("PDF를 적재하려면 무엇을 설치하나요?", 'pip install "ragsql[pdf]"'),
    Query("How do I install PDF support?", 'pip install "ragsql[pdf]"'),
    Query("Which strategies does the retrieval strategy comparison table list?", "| Vector Only"),
]

CODE_QUERIES = [
    Query("rounding margin for the float32 exact scan", "def _float_scan_margin("),
    Query("choose list_contains or IN unnest to rescore chunk ids", "def _rescore_id_filter("),
    Query("pick which metadata keys get typed shadow columns", "def _choose_typed_keys("),
    Query("extract visible text from an HTML page", "def html_to_text("),
    Query("read the text or content field of each JSONL record", "def jsonl_records("),
    Query("document id from a hash of the relative path", "def doc_id_for("),
    Query("make sure a file is really gone before SYNC prunes it", "def _confirmed_deleted("),
    Query("compare a probe embedding with the stored vector", "def _same_vector("),
    Query("reuse stored embeddings for unchanged chunk text", "def _embed_chunks("),
    Query("split source code where a blank line precedes an unindented line", "_top_level_blocks("),
    Query("where are local embedding models cached on disk", "def default_model_cache("),
    Query("list files under a folder that gitignore does not exclude", "def walk("),
    Query("translate a metadata filter predicate into SQL", "def _compile_predicate("),
    Query("describe which documents SYNC removes in EXPLAIN", "def _prune_detail("),
    Query("DuckDB backend: drop the in-memory HNSW shadow table", "def _drop_shadow("),
    Query("folder watcher: take a snapshot of file times and sizes", "def snapshot("),
    Query("web UI server that refuses to share a busy port on Windows", "class _UIServer("),
    Query("validate CHUNK BY options when planning INGEST", "def _plan_ingest("),
    Query("make an INGEST glob relative to the root directory", "def relative_pattern("),
    Query("does a stored source path match a glob pattern", "def source_matches("),
    Query("exact float scan with double precision rescore near the k-th score", "_float_exact("),
    Query("SQL expression for a typed metadata shadow column", "def _typed_column_sql("),
    Query("read vector_weight, bm25_weight and fusion options of HYBRID MATCH", "_hybrid_options("),
    Query("separate metadata filters from the search predicate in WHERE", "def _split_where("),
]

_POLICIES = [
    ("연차휴가", "HR"),
    ("병가", "SK"),
    ("경조휴가", "FM"),
    ("출장", "TR"),
    ("경비 정산", "EX"),
    ("재택근무", "RW"),
    ("교육 지원", "ED"),
    ("장비 지급", "EQ"),
    ("보안 점검", "SC"),
    ("복리후생 포인트", "BN"),
]
# (section, subsection, body template, question template). Bodies never name the policy.
_SKELETON = [
    ("신청 절차", "신청 기한", "사용 예정일 {n}영업일 전까지 그룹웨어에 등록합니다.", "신청 기한"),
    ("신청 절차", "승인", "팀장 승인 후 담당 부서가 {n}일 안에 검토합니다.", "승인 절차"),
    ("한도", "기본 한도", "1인당 연간 최대 {n}회까지 가능합니다.", "기본 한도"),
    ("한도", "이월", "남은 한도는 다음 해 {n}월 말까지 이월할 수 있습니다.", "이월 기준"),
    ("예외", "긴급한 경우", "긴급한 경우 사후 {n}일 이내에 증빙을 제출합니다.", "긴급 예외"),
]


_FILLER = [
    "접수된 내용은 담당자가 확인한 뒤 처리 결과를 사내 메일로 안내합니다. 처리 중에는 "
    "그룹웨어의 진행 상태 화면에서 단계를 볼 수 있으며, 반려되면 사유를 확인해 다시 "
    "신청할 수 있습니다. 문의는 사내 메신저의 운영 채널로 해 주세요.",
    "세부 기준은 매년 1월에 개정될 수 있으며, 개정 내용은 공지 게시판에 먼저 올라옵니다. "
    "기준이 바뀐 해에는 이전 기준으로 처리된 건을 소급해 다시 계산하지 않습니다. 해석이 "
    "필요한 경우 담당 부서의 판단을 따릅니다.",
]


def handbook_corpus() -> tuple[dict[str, str], list[Query]]:
    files: dict[str, str] = {}
    queries: list[Query] = []
    for p, (policy, code) in enumerate(_POLICIES):
        lines = [f"# {policy} 규정", "", "이 문서는 사내 공통 절차를 따릅니다.", ""]
        current = None
        for s, (section, sub, body, ask) in enumerate(_SKELETON):
            if section != current:
                lines += [f"## {section}", ""]
                current = section
            form = f"{code}-{100 + 7 * p + s}"
            evidence = f"관련 양식: {form}."
            text = body.format(n=2 + (p + s) % 5) + " " + evidence + " " + _FILLER[s % 2]
            lines += [f"### {sub}", "", text, ""]
            queries.append(Query(f"{policy} {ask} 알려 주세요", evidence, "context"))
            queries.append(Query(f"{form} 양식 용도 알려 주세요", evidence, "body"))
        files[f"handbook/{code.lower()}.md"] = "\n".join(lines)
    return files, queries


# --- evaluation -----------------------------------------------------------------------------

_WORD = re.compile(r"[0-9A-Za-z가-힣]+")


def _norm(text: str) -> str:
    return " ".join(text.split())


def classify(queries: Sequence[Query], files: dict[str, str]) -> list[Query]:
    """Type each docs query: `context` if a query word is only in its section's headings."""
    sections = [sec for text in files.values() for sec in markdown_sections(text)]
    out = []
    for q in queries:
        sec = next((s for s in sections if _norm(q.evidence) in _norm(s[1])), None)
        assert sec is not None, f"evidence not found: {q.evidence!r}"
        path, text = sec
        body = text.split("\n", 1)[1] if "\n" in text else ""
        body_words = {w.lower() for w in _WORD.findall(body)}
        head_words = {w.lower() for w in _WORD.findall(" ".join(path))}
        words = {w.lower() for w in _WORD.findall(q.text) if len(w) > 1}
        kind = "context" if (words & head_words) - body_words else "body"
        out.append(Query(q.text, q.evidence, kind))
    return out


class CachingEmbedder:
    """Embeds each distinct text once across chunkers."""

    def __init__(self, inner: EmbeddingProvider) -> None:
        self.inner = inner
        self.cache: dict[str, tuple[float, ...]] = {}

    def embed(self, texts: Sequence[str], *, model: str | None = None) -> list[tuple[float, ...]]:
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            self.cache.update(zip(missing, self.inner.embed(missing, model=model), strict=True))
        return [self.cache[t] for t in texts]


def build_engine(files: dict[str, str], chunker: Chunker, embedder: CachingEmbedder):
    records: list[ChunkRecord] = []
    texts: list[tuple[str, str, int, str]] = []
    for source, text in files.items():
        doc_id = re.sub(r"\W", "_", source)
        for i, chunk in enumerate(chunker(source, text)):
            texts.append((source, doc_id, i, chunk))
    t0 = time.perf_counter()
    vectors = embedder.embed([t for *_, t in texts])
    embed_s = time.perf_counter() - t0
    for (source, doc_id, i, chunk), vec in zip(texts, vectors, strict=True):
        records.append(
            ChunkRecord(
                chunk_id=f"{doc_id}_{i:04d}",
                doc_id=doc_id,
                source=source,
                content=chunk,
                embedding=vec,
                metadata={},
                chunk_index=i,
            )
        )
    backend = DuckDBBackend()
    backend.upsert_chunks("bench", records)
    stats = {
        "chunks": len(records),
        "avg_chars": sum(len(r.content) for r in records) / max(len(records), 1),
        "embed_s": embed_s,
    }
    return Engine(backend=backend, embedder=embedder), stats


MODES = {
    "vector": "content SIMILAR TO '{q}'",
    "keyword": "content KEYWORD MATCH '{q}'",
    "hybrid": "content HYBRID MATCH '{q}'",
}


def _rank(engine: Engine, mode: str, q: Query, window: int | None) -> tuple[int | None, int]:
    expand = f" EXPAND WINDOW {window}" if window else ""
    sql = (
        f"SELECT content FROM bench WHERE {MODES[mode].format(q=q.text.replace(chr(39), '´'))}"
        f" LIMIT {K}{expand}"
    )
    rows = engine.execute(sql).rows
    ev = _norm(q.evidence)
    rank = next((i for i, r in enumerate(rows, 1) if ev in _norm(r["content"])), None)
    top3_chars = sum(len(r["content"]) for r in rows[:3])
    return rank, top3_chars


def evaluate(engine: Engine, queries: Sequence[Query]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    runs = [(m, None) for m in MODES] + [("hybrid", 1)]
    for mode, window in runs:
        key = mode + ("+window1" if window else "")
        per_kind: dict[str, list[tuple[int | None, int]]] = {}
        for q in queries:
            per_kind.setdefault(q.kind, []).append(_rank(engine, mode, q, window))
            per_kind.setdefault("all", []).append(per_kind[q.kind][-1])
        out[key] = {
            kind: {
                "n": len(r),
                "r1": sum(1 for x, _ in r if x and x <= 1) / len(r),
                "r3": sum(1 for x, _ in r if x and x <= 3) / len(r),
                "r5": sum(1 for x, _ in r if x and x <= 5) / len(r),
                "mrr": sum(1 / x for x, _ in r if x) / len(r),
                "top3_chars": sum(c for _, c in r) / len(r),
            }
            for kind, r in per_kind.items()
        }
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RAGSQL chunking benchmark (#80).")
    parser.add_argument("--provider", choices=["mock", "local"], default="mock")
    parser.add_argument("--ref", default="v0.10.0", help="git ref for the docs and code corpora")
    parser.add_argument("--corpus", nargs="*", default=["docs", "handbook", "code"])
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    if args.provider == "local":
        from ragsql.providers.local import LocalEmbeddingProvider

        inner: EmbeddingProvider = LocalEmbeddingProvider()
    else:
        inner = MockEmbeddingProvider()
    embedder = CachingEmbedder(inner)

    corpora: dict[str, tuple[dict[str, str], list[Query], dict[str, Chunker]]] = {}
    if "docs" in args.corpus:
        files = docs_corpus(args.ref)
        corpora["docs"] = (files, classify(DOCS_QUERIES, files), MD_CHUNKERS)
    if "handbook" in args.corpus:
        files, queries = handbook_corpus()
        corpora["handbook"] = (files, queries, MD_CHUNKERS)
    if "code" in args.corpus:
        files = code_corpus(args.ref)
        for q in CODE_QUERIES:
            assert any(q.evidence in t for t in files.values()), q.evidence
        corpora["code"] = (
            files,
            [Query(q.text, q.evidence, "code") for q in CODE_QUERIES],
            CODE_CHUNKERS,
        )

    results: dict[str, Any] = {}
    for name, (files, queries, chunkers) in corpora.items():
        kinds = {}
        for q in queries:
            kinds[q.kind] = kinds.get(q.kind, 0) + 1
        print(f"\n## {name}: {len(files)} files, queries {kinds}")
        for label, chunker in chunkers.items():
            engine, stats = build_engine(files, chunker, embedder)
            metrics = evaluate(engine, queries)
            engine.close()
            results[f"{name}/{label}"] = {"stats": stats, "metrics": metrics}
            print(
                f"- {label}: chunks={stats['chunks']}, avg_chars={stats['avg_chars']:.0f}, "
                f"embed={stats['embed_s']:.1f}s"
            )
            for mode, by_kind in metrics.items():
                cells = "  ".join(
                    f"{kind}: R1 {m['r1']:.2f} R3 {m['r3']:.2f} R5 {m['r5']:.2f} "
                    f"MRR {m['mrr']:.2f} ({m['top3_chars']:.0f}c)"
                    for kind, m in sorted(by_kind.items())
                )
                print(f"    {mode:15s} {cells}")
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
