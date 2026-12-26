**English** | [한국어](https://github.com/jinwoo1125/ragsql/blob/main/README.ko.md)

# RAGSQL

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/jinwoo1125/ragsql/blob/main/LICENSE)

> **Stop writing RAG glue code.** Query local folders, PDFs, Office docs, and CSVs with declarative SQL on embedded DuckDB — hybrid search (Vector + BM25), reranking, citations, `EXPLAIN ANALYZE`, and a local MCP server, with zero database server setup.

![RAGSQL Demo](https://raw.githubusercontent.com/jinwoo1125/ragsql/main/assets/demo.gif)

---

## 3-Minute Setup for Claude / Cursor (MCP)

Index a local folder (notes, docs, code) and expose it to Claude Code, Claude Desktop, Cursor, or Antigravity as a local stdio MCP server:

```bash
# Print ready-to-paste JSON for Cursor / Claude Desktop (uses the ~128 MB multilingual 'fast' preset):
uvx --from "ragsql[mcp,local]" ragsql mcp-config --watch ./notes --embed-model fast

# Or register directly in Claude Code:
claude mcp add ragsql -- uvx --from "ragsql[mcp,local]" ragsql mcp --watch ./notes --db ./notes.duckdb --provider local --embed-model fast
```

Or try the 1-minute interactive tour in your terminal:

```bash
pip install "ragsql[local]"
ragsql demo --provider local --embed-model fast   # ~128 MB multilingual model (default is ~1.2 GB)
```

---

## How RAGSQL Compares

| | RAGSQL | Vector DBs (Chroma / Qdrant) | RAG Frameworks (LlamaIndex / LangChain) |
| :--- | :--- | :--- | :--- |
| **Setup** | Embedded DuckDB (`:memory:` or 1 file), zero server | Embedded or separate server/container | Python app code + external vector store |
| **Query & Debugging** | Declarative SQL + `EXPLAIN ANALYZE` + local UI (`ragsql ui`) | SDK/REST calls, limited query planner visibility | Imperative glue code, external tracing needed |
| **Hybrid + Filters + Top-N** | `HYBRID MATCH` (Weighted/RRF), `NOT SIMILAR TO`, `PER col TOP n`, `EXPAND WINDOW` | Varies by engine; often requires custom post-processing | Must wire retrievers, rerankers, and filters manually |
| **Folder Sync** | Built-in `INGEST ... SYNC` (incremental re-embed + `.gitignore`) | Manual chunking and diffing | Separate loader + ingestion pipeline |
| **Built-in MCP & UI** | `ragsql mcp --watch DIR`, `ragsql mcp-config`, `ragsql ui` | Separate integrations | Separate packages / servers |

---

## What is RAGSQL?

Relational databases are fast and easy to reason about because developers declare *what* they want in SQL while a **Query Optimizer** decides *how* to execute it efficiently. In contrast, most RAG (Retrieval-Augmented Generation) pipelines are written as imperative glue code with no query planner, no automatic optimization, and poor observability.

**RAGSQL** brings declarative SQL and a rule-based query optimizer to local RAG workflows:

- **One Declarative Language for RAG**: Express document ingestion and sync (`INGEST ... SYNC`), metadata filters (`IS NULL`, `LIKE`, `NOT`, ...), hybrid retrieval (`SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH` with weighted or RRF fusion), reranking (`RERANK TOP K`), context expansion (`EXPAND WINDOW`), deletion (`DELETE FROM`), LLM generation (`ASK ... WITH CITATIONS`), and profiling (`EXPLAIN ANALYZE`) in clean SQL syntax. See [SQL at a Glance](#sql-at-a-glance).
- **Built-in Rule-Based Query Optimizer (`optimize=True/False`)**:
  1. **Metadata Pre-Filter Pushdown**: pushes metadata filters into DuckDB *before* vector/BM25 scoring (`prefilter` vs `postfilter`). Both modes return identical rows and scores; only where the filter runs differs.
  2. **Semantic Cache Lookup**: reuses results for `SIMILAR TO` and answers for `ASK` when cosine similarity is at least 0.99 and numeric literals and code tokens match in order. Set `Engine(semantic_cache_threshold=...)` to tune similarity. `KEYWORD MATCH` and `HYBRID MATCH` hit only on the exact query (case- and whitespace-normalized), because near-identical embeddings can still differ in keywords (e.g. `2025` vs `2026`). The cache is LRU-bounded (256 entries) and invalidated on `INGEST` / `DELETE` / `DROP`.
  3. **Adaptive Reranking**: can skip reranking when the top candidate leads the runner-up by at least 15% (`(s1 - s2) / s1 >= 0.15`). Enabled by default with the mock reranker. Opt in with a real reranker using `--adaptive-rerank` or `Engine(adaptive_rerank=True)`.
  4. **Candidate Pruning**: automatically selects a first-stage candidate fetch limit (`max(top_k * 4, 20)`) when `LIMIT` is omitted.
- **Zero Server Setup**: Runs embedded on **DuckDB** (`:memory:` or a single local `.duckdb` file), with deterministic offline Mock providers for instant testing and zero-dependency OpenAI/Ollama-compatible HTTP providers for real models.
- **Multilingual Tokenization**: Built-in Unicode + Hangul bigram BM25 and feature hashing work cleanly across both English and Korean corpora. On 103 Korean queries with varied endings and particles, BM25 alone reaches MRR@5 0.88 and hybrid search Recall@3 0.95; stemming and n-gram variants did not meaningfully beat it (at most +0.02 MRR, within noise; #73, `benchmarks/run_korean_bm25.py`). A known gap: a two-syllable word with a particle (`집에`) does not match its bare stem (`집`).

> **Reranker**: the default reranker is the offline, lexical-overlap `MockRerankerProvider` (it ignores the `RERANK BY '<model>'` name). For real reranking use `--reranker cohere|jina` or a self-hosted `/rerank` server (see [Real Rerankers](#real-rerankers-cohere-jina-self-hosted)), or plug in your own `RerankerProvider` (see [Using Your Own Reranker](#using-your-own-reranker)).

---

## Architecture

```text
[RAGSQL Query]
      │
      ▼
1. Parser (Lark LALR(1) EBNF → Immutable AST)
      │
      ▼
2. Planner & Rule-Based Optimizer (optimize=True / False)
   ├── Metadata Pre-Filter Pushdown
   ├── Semantic Cache Lookup
   ├── Candidate Pruning
   └── Adaptive Reranking
      │
      ├──► StorageBackend (DuckDB: Metadata Filter + Cosine Vector + BM25 + Hybrid)
      └──► AI Providers (Offline Mock / OpenAI / Local Ollama via `/v1`)
      │
      ▼
3. Structured Result (QueryResult / AskResult + Citations / EXPLAIN ANALYZE Report)
```

---

## Installation

```bash
pip install ragsql
# with the MCP server:
pip install "ragsql[mcp]"
# with PDF ingest (or "ragsql[docs]" for every optional document parser):
pip install "ragsql[pdf]"
# with in-process embeddings (no server, no API key):
pip install "ragsql[local]"
```

Run `ragsql --version` or `ragsql -V` to print the installed version.

To run the examples and benchmarks, or to contribute, install from source:

```bash
git clone https://github.com/jinwoo1125/ragsql.git
cd ragsql
uv sync                  # core
uv sync --extra mcp      # core + MCP server
```

## Quickstart (1 Minute)

After `pip install`, `ragsql demo` ingests a small handbook shipped in the package (18 files, Korean and English) and walks through keyword vs. semantic search, a filtered hybrid search under `EXPLAIN ANALYZE`, and `ASK` with citations:

```bash
pip install "ragsql[local]"   # real semantic search in-process; first run downloads ~1.2 GB
ragsql demo                   # about 1 s once the model is cached
```

Without the `local` extra, `ragsql demo` runs on the offline mock embedder and says how to get real embeddings. `--provider` picks another embedder, and `--db` keeps the demo collection in a file.

From a source checkout:

```bash
# Run the end-to-end demo script (works completely offline without API keys)
uv run ragsql -f examples/demo.sql

# Launch the interactive SQL shell
uv run ragsql
```

### Python API

Run from the repository root (`INGEST` paths resolve against the working directory):

```python
from ragsql import Engine

engine = Engine()  # Embedded DuckDB (:memory:) + offline deterministic Mock providers

engine.execute("""
    INGEST FROM 'examples/sample_docs/*.md'
    INTO knowledge_base
    CHUNK BY (size = 300, overlap = 40)
    WITH METADATA (category = 'policy', year = 2026);
""")

result = engine.execute("""
    ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
    WITH CONTEXT (
        SELECT chunk_id, content, source
        FROM knowledge_base
        WHERE category = 'policy'
          AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
        LIMIT 10
        RERANK TOP 2
    )
    WITH CITATIONS;
""")

print(result.answer)
for c in result.citations:
    print(c.chunk_id, c.source, round(c.score, 4))
```

Output (the sample documents are Korean; the Mock LLM echoes the top context chunk):

```text
[Mock Answer] # 연차 및 휴가 규정 (가상 샘플 문서)
dc3709923960_0000 examples/sample_docs/hr_leave.md 1.0
8800f9e44f40_0000 examples/sample_docs/expense.md 0.1665
```

### Tabular ingestion

With `text_col` set, SQL INGEST reads CSV and Parquet as rows. Other columns become
metadata unless you set `metadata_cols`.

```sql
INGEST FROM 'reports/*.parquet' INTO reports
WITH (text_col = 'body', id_col = 'report_id', metadata_cols = 'team,year')
SYNC;
```

Python's `engine.ingest_table("reports.csv", "reports", text_col="body")` also
accepts Parquet paths and globs. Install `pandas` or `polars pyarrow` for the
respective DataFrame example.

```python
import pandas as pd

from ragsql import Engine

engine = Engine()
rows = pd.DataFrame({"id": ["p1"], "body": ["Travel expense policy"], "team": ["finance"]})
engine.ingest_dataframe(rows, "reports", source="policies", text_col="body", id_col="id")
```

```python
import polars as pl

from ragsql import Engine

engine = Engine()
rows = pl.DataFrame({"id": ["p1"], "body": ["Travel expense policy"], "team": ["finance"]})
engine.register_dataframe("policies", rows)
engine.execute(
    "INGEST FROM 'policies' INTO reports WITH (format = 'dataframe', text_col = 'body', id_col = 'id')"
)
```

Use the same source name and row ID to update a row. Without an explicit ID, row
numbers start at zero. `SYNC` (or `sync=True` in Python) removes stale rows within
the selected source. Short cells yield one chunk and long cells use `CHUNK BY`.

### Joining tables and searching collections

Create a regular table in the same DuckDB file before opening RAGSQL. For example,
create `acl(source VARCHAR, principal VARCHAR, label VARCHAR)` and insert rows
with the collection's source paths and permitted principals.

```sql
SELECT kb.source, content, acl.label
FROM kb JOIN acl ON kb.source = acl.source
WHERE acl.principal = 'alice' AND content SIMILAR TO 'travel expenses'
LIMIT 5;

SELECT source, content, SCORE() FROM manuals, tickets
WHERE content HYBRID MATCH 'travel expenses' LIMIT 5;
```

The first search filters eligible chunks before scoring and fetches `acl.label`
after top-k. The second merges per-collection rankings with RRF. Vector and hybrid
search require matching embedding models and dimensions across collections.
See the [language specification](docs/spec.md) for the JOIN and fusion rules.

### Semantic exclusion

```sql
SELECT source, SCORE() FROM kb
WHERE content SIMILAR TO 'async Python APIs'
  AND content NOT SIMILAR TO 'Django Celery workers'
LIMIT 10;
```

Attach one exclusion to a positive `SIMILAR TO` with `AND`. A chunk qualifies when its positive cosine exceeds its negative cosine by more than `delta`. Results rank by the positive score. The default margin is `0.0`. append `(delta = 0.05)` to the exclusion to tighten it. Indexed searches use an exact scan if over-fetch returns too few eligible chunks. `EXPLAIN ANALYZE` shows the path taken, and Python's `debug=True` includes the exclusion score and margin.

### Opt-in ASK abstention

```sql
ASK 'How do I report a lost laptop?'
WITH CONTEXT (
    SELECT content FROM kb WHERE content SIMILAR TO 'lost laptop reporting' LIMIT 10
)
ABSTAIN BELOW 0.6 WITH CITATIONS;
```

The threshold is an example. Calibrate it for your embedding model and collection. The gate reads the best retrieved cosine before reranking. An empty context or a score below the threshold skips reranking and LLM generation and returns a short abstention message without citations. A score equal to the threshold passes. Gated requests bypass the semantic cache. With an HNSW index, confidence reflects the candidates the index returned.

In Python, pass the threshold in SQL or call `engine.execute(ask_sql, abstain_below=0.6)` with an `ASK` that leaves the SQL clause out. The result includes `abstained`, `context_confidence` and `abstain_below`. `EXPLAIN ANALYZE` reports the decision as `AskAbstentionGate`.

### Async execution

`AsyncEngine` accepts the same constructor options as `Engine`, or an existing engine.
Use an async context manager to close the DuckDB connection when the block exits.

```python
import asyncio
from ragsql import AsyncEngine


async def main():
    async with AsyncEngine() as engine:
        await engine.execute("INGEST FROM 'examples/sample_docs/*.md' INTO kb")
        result = await engine.execute(
            "SELECT source, content FROM kb WHERE content KEYWORD MATCH '연차 이월' LIMIT 3"
        )
        print(result.rows)


asyncio.run(main())
```

`AsyncEngine` supports SQL, table and DataFrame ingestion, DataFrame registration and
cache control. It runs operations in worker threads and serializes them per engine.
Canceling an await stops the wait. A synchronous operation already running keeps its
lock until it finishes.

### LangChain and LlamaIndex

Install `ragsql[langchain]` or `ragsql[llamaindex]`. Either adapter accepts an
`Engine` or `AsyncEngine` with an ingested collection. These examples use
`engine` and `knowledge_base` from the Python API example.

```python
from ragsql.adapters.langchain import RAGSQLRetriever

retriever = RAGSQLRetriever(engine, "knowledge_base", mode="hybrid", k=5)
documents = retriever.invoke("연차 이월")
```

```python
from ragsql.adapters.llamaindex import RAGSQLRetriever

retriever = RAGSQLRetriever(engine, "knowledge_base", mode="hybrid", k=5)
nodes = retriever.retrieve("연차 이월")
```

Use `ainvoke()` or `aretrieve()` from async code. Both adapters carry chunk IDs,
sources, metadata and scores, and accept scalar equality filters, reranking and
window expansion. See the [LangChain retriever interface](https://reference.langchain.com/python/langchain-core/retrievers/BaseRetriever)
and [LlamaIndex retriever interface](https://developers.llamaindex.ai/python/framework-api-reference/retrievers/).

### SQL at a Glance

```sql
-- Load files. Re-ingesting a file replaces its chunks, but only changed chunks are
-- embedded again; SYNC also removes the chunks of files under this pattern that
-- were deleted from disk or are now ignored.
INGEST FROM 'examples/sample_docs/*.md' INTO kb
  CHUNK BY (size = 300, overlap = 40)
  WITH METADATA (category = 'policy', year = 2026)
  SYNC;

-- Metadata filters + a positive search predicate, then rerank and widen the context.
SELECT chunk_id, source, SCORE() AS score
FROM kb
WHERE year >= 2025
  AND source NOT LIKE '%security%'
  AND (owner IS NULL OR NOT category IN ('legacy'))
  AND content HYBRID MATCH '연차 이월 최대 일수' (fusion = 'rrf')
LIMIT 10
RERANK TOP 2
EXPAND WINDOW 1;

-- Remove chunks by metadata (search predicates are not allowed here).
DELETE FROM kb WHERE source LIKE '%/security.md' OR year < 2024;

-- Opt in to approximate (HNSW) vector search for a large collection.
CREATE VECTOR INDEX ON kb;
```

| Feature | Syntax | Notes |
| :--- | :--- | :--- |
| Metadata filters | `=`, `!=`, `<`, `<=`, `>`, `>=`, `IN (...)`, `IS [NOT] NULL`, `[NOT] LIKE`, `AND` / `OR` / `NOT`, `( )` | A missing key makes every filter false except `IS NULL`. `LIKE` is case-sensitive and matches strings only: `%` any run, `_` one character, `\` escapes. `NOT (k = 'x')` also keeps chunks without `k`; `k != 'x'` does not. |
| Search | `SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH '<q>' (vector_weight = 0.7, bm25_weight = 0.3, fusion = 'weighted' \| 'rrf', rrf_k = 60)` | One search predicate per `SELECT`, combined with filters by `AND`. `fusion = 'rrf'` (Reciprocal Rank Fusion) uses ranks instead of min-max-normalized scores, so it ignores score scale. |
| Per-group top-N | `PER <column> TOP <n>` | Keeps at most `n` highest-scoring chunks per distinct value of `<column>` (built-in or metadata key). Combines with optional `LIMIT` for a global cap, and always uses exact window execution (bypassing HNSW). |
| Neighbouring chunks | `EXPAND WINDOW <n>` | After `RERANK`, each hit's content is widened with up to `n` chunks before and after it in the same document. Hits whose windows overlap or touch merge into one, keeping the best rank and score. |
| Delete chunks | `DELETE FROM <collection> [WHERE <filters>]` | Without `WHERE`, every chunk is deleted but the collection stays. Chunks and their BM25 index go in one transaction. |
| Vector index | `CREATE VECTOR INDEX ON <collection>`, `DROP VECTOR INDEX ON <collection>` | Opt-in HNSW index (DuckDB `vss`) for `SIMILAR TO`, with or without metadata filters, when it has a candidate limit (`LIMIT`, or the 20 candidates the optimizer gives `RERANK` without `LIMIT`). Approximate: the returned rows keep exact scores and order, but a few of the exact top rows can be missed. Other searches stay exact. The setting is saved in the file, but the index lives in memory and is rebuilt on first use after a reopen. See [Vector index](#vector-index-create-vector-index). |
| Prune deleted or ignored files | `INGEST ... SYNC` | Removes indexed documents within the pattern whose files are gone or now ignored. If the pattern now matches no file, it is still an error, so a typo or an unmounted disk cannot empty a collection. `EXPLAIN INGEST ... SYNC` previews what would be removed. |
| Re-ingest | `INGEST` again (with or without `SYNC`) | Only chunks whose text changed are embedded again; unchanged ones reuse their stored embedding, checked first by re-embedding one of them. With `--provider local`, re-ingesting 77 files (1,967 chunks) took 0.54 s with nothing changed and 1.38 s with half the files edited, against 34 s for a full re-embed (`benchmarks/run_incremental.py`). |
| Other | `ASK '<q>' WITH CONTEXT (SELECT ...) [WITH CITATIONS]`, `EXPLAIN [ANALYZE] ...`, `SHOW COLLECTIONS`, `DROP COLLECTION <collection>` | |

The full grammar and semantics are in [`docs/spec.md`](https://github.com/jinwoo1125/ragsql/blob/main/docs/spec.md) (Korean).

### Connecting OpenAI or Local Ollama

API keys are **never hardcoded**. Pass them via the `OPENAI_API_KEY` environment variable (sent only to the official OpenAI endpoint) or connect to a local Ollama server:

```python
from ragsql import Engine
from ragsql.providers import OpenAICompatEmbeddingProvider, OpenAICompatLLMProvider

# OpenAI (reads OPENAI_API_KEY from environment)
engine = Engine(
    embedder=OpenAICompatEmbeddingProvider(default_model="text-embedding-3-small"),
    llm=OpenAICompatLLMProvider(default_model="gpt-4o-mini"),
)

# Local Ollama (no API key required)
local_engine = Engine(
    embedder=OpenAICompatEmbeddingProvider(
        base_url="http://localhost:11434/v1",
        default_model="nomic-embed-text",
    ),
    llm=OpenAICompatLLMProvider(
        base_url="http://localhost:11434/v1",
        default_model="llama3.2",
    ),
)
```

### Local Embeddings Without a Server (`ragsql[local]`)

`--provider local` embeds in-process with [fastembed](https://github.com/qdrant/fastembed) (ONNX Runtime, no PyTorch): no Ollama server and no API key. The LLM for `ASK` stays the offline mock.

The local extra needs an ONNX Runtime wheel for your Python version and platform. The CI demo uses Python 3.12. On Intel macOS, check the [ONNX Runtime 1.23.2 wheels](https://pypi.org/project/onnxruntime/1.23.2/#files) and the version range required by fastembed.

```bash
pip install "ragsql[local]"
ragsql --provider local -c "INGEST FROM 'docs/*.md' INTO kb; SELECT source FROM kb WHERE content SIMILAR TO 'how many vacation days carry over' LIMIT 3;"
```

```python
from ragsql import Engine
from ragsql.providers import LocalEmbeddingProvider

engine = Engine(embedder=LocalEmbeddingProvider())  # default_model="google/embeddinggemma-300m"
```

- **Default model:** `google/embeddinggemma-300m` (768-dim, multilingual, 2048-token window; Gemma terms). On the hard-negative benchmark it scores the same as Ollama's `embeddinggemma` (vector MRR@5 0.911, against 0.644 for the mock). The comparison of candidates is in [#81](https://github.com/jinwoo1125/ragsql/issues/81).
- **First use downloads the model once** (about 1.2 GB) into `FASTEMBED_CACHE_PATH`, or else a per-user cache (`~/.cache/ragsql/models`, `~/Library/Caches/ragsql/models` on macOS, `%LOCALAPPDATA%\ragsql\models` on Windows). After that it works offline.
- **Other models:** any fastembed text model via `--embed-model` or `EMBED USING '<model>'`, e.g. `minishlab/potion-multilingual-128M` (0.5 GB, much faster, lower quality).
- **The model is recorded on the collection.** An `INGEST` without `EMBED USING` stores the model id, so a collection is never extended with vectors from a different model.

### Real Rerankers (Cohere, Jina, self-hosted)

`HTTPRerankerProvider` calls any Cohere-style `/rerank` endpoint (Cohere v2, Jina, vLLM, Infinity). From the CLI or MCP server, pick a hosted preset; the key is read from its env var and sent only to that provider:

```bash
COHERE_API_KEY=... ragsql --reranker cohere   # default model rerank-v5.0-pro
JINA_API_KEY=...   ragsql --reranker jina     # default model jina-reranker-v3.5
ragsql --reranker cohere --rerank-model rerank-v4.0-fast
```

`RERANK BY '<model>' TOP k` overrides the model per query; plain `RERANK TOP k` uses the default. A self-hosted server needs no key on localhost:

```python
from ragsql import Engine
from ragsql.providers import HTTPRerankerProvider

engine = Engine(
    reranker=HTTPRerankerProvider(
        base_url="http://localhost:8000/v1", default_model="BAAI/bge-reranker-v2-m3"
    )
)
```

### Using Your Own Reranker

Any object with this `rerank` method works as a `RerankerProvider`:

```python
from ragsql import Engine


class MyReranker:  # implements ragsql.providers.RerankerProvider
    def rerank(self, query, documents, *, top_k, model=None):
        # Call your reranker here; return (document index, score) pairs, best first.
        scores = [float(len(set(query) & set(doc))) for doc in documents]
        ranked = sorted(enumerate(scores), key=lambda item: -item[1])
        return ranked[:top_k]


engine = Engine(reranker=MyReranker())
```

### Supported File Formats

`INGEST` picks a loader by file extension:

| Extension | How it is read |
| :--- | :--- |
| `.md`, `.txt`, any other UTF-8 text | Sliding-window chunks (prefers paragraph and whitespace breaks) |
| `.html`, `.htm` | Visible text only (`<script>`, `<style>`, `<head>` dropped), one line per block element |
| `.jsonl` | One record per line: its `"text"` or `"content"` string, else the whole JSON. Records are chunked separately, so no chunk mixes two records |
| `.pdf` | Text of each page; needs `pip install "ragsql[pdf]"` (or `ragsql[docs]`). Metadata: `page` (where the chunk starts) |
| `.docx` | Paragraphs and tables, split into sections at headings. Metadata: `heading` |
| `.pptx` | Text of each slide in presentation order, chunked per slide. Metadata: `slide` |
| `.xlsx` | Each sheet as rows of tab-separated cells, chunked per sheet. Metadata: `sheet` |
| Source code (`.py`, `.js`, `.ts`, `.go`, `.rs`, `.java`, `.c`, `.cpp`, ...) | Whole top-level blocks (functions, classes) packed up to `size`. A longer block is split at its nested definitions (methods) for the common languages, then falls back to sliding windows. Metadata: `language`, `symbol` (the first definition in the chunk, or the one it continues) |

DOCX, PPTX and XLSX are read with the standard library only (they are zip archives of XML), so they need no extra. Loader metadata is filterable like any other key (`WHERE slide = 3`, `WHERE language = 'go'`); `WITH METADATA` wins when it sets the same key.

**Structure-aware chunking (opt-in).** By default a chunk carries no trace of where it came from: a chunk under "Leave policy › Carryover › Limits" may never say "leave". Two `CHUNK BY` options add that context:

```sql
INGEST FROM 'docs/**/*.md' INTO kb
  CHUNK BY (strategy = 'markdown', prefix = 'title');
```

- `strategy = 'markdown'` chunks Markdown files at headings (outside fenced code). Adjacent sibling sections are packed up to `size`, a longer section is split into windows, and each chunk gets a `section` metadata key such as `Leave policy > Carryover`. Other formats keep their loader.
- `prefix = 'title'` puts `[document title]` on the first line of every chunk: the Markdown `#` title, else the file path. `prefix = 'path'` puts the most specific location instead: the heading path, `file > Class > method` for code, or the heading, slide or sheet for Office files.
- The prefix is stored in `content`, so it is embedded, matched by BM25 and shown to the LLM. Changing these options re-chunks a file on its next `INGEST`; existing collections are unchanged until then.

On this repository's README/spec (31 queries, `embeddinggemma-300m`, `HYBRID MATCH`), `strategy = 'markdown', prefix = 'title'` raised Recall@1 from 0.68 to 0.90 while returning fewer characters. Heading splits without a prefix lose the document context when many documents share the same section names, so use them with a prefix (`benchmarks/run_chunking_eval.py`, #80).

**Ignored files.** A wildcard pattern skips what `git` would ignore: `.gitignore` files under the working directory, plus a default list (`.git`, `node_modules`, virtualenvs, caches, `dist`/`build`/`target`, lock files, `.duckdb` files). A file named without wildcards is always read, and `INGEST ... WITH (respect_gitignore = false)` turns the rules off. `INGEST ... SYNC` removes stored chunks for ignored files matched by the pattern, even when every matching file is ignored. The files stay on disk, and indexed documents outside the pattern stay in the collection.

**Unreadable files.** A file that cannot be read (not UTF-8, a damaged PDF or Office file, a missing extra, over the size limit) is skipped and reported with its reason; the other files are still ingested. When every matched file fails, the statement fails with the first error.

### File Access Policy

By default `INGEST` only reads files **inside the working directory** (for the MCP server, the directory it runs in). Absolute paths, `..` and symlinks that lead outside it are rejected, and each file is limited to **10 MiB**. To ingest files elsewhere, opt in explicitly:

```bash
uv run ragsql --allow-outside-root
```

(`Engine(allow_outside_root=True)` in Python.)

---

## MCP Server (Claude Code, Cursor, Claude Desktop, Antigravity)

RAGSQL ships with a local **stdio MCP server** (`ragsql mcp`, no open network ports) with three tools:

- `search(query, k=5, mode="hybrid"|"vector"|"keyword", filters={...}, window=0, collection=...)`: the best chunks as JSON (`chunk_id`, `source`, `score`, `content`). `filters` are metadata equalities; `window` adds neighbouring chunks of the same file.
- `list_collections()`: collections and chunk counts as JSON.
- `execute(sql)`: any RAGSQL statement, with the syntax in its description, for everything else (`INGEST`, `EXPLAIN ANALYZE`, `ASK`, `DELETE`, ...).

It needs the optional `mcp` extra (see [Installation](#installation)). `INGEST` paths resolve against the server's working directory (add `--allow-outside-root` to read other folders).

### Index a folder and keep it in sync (`--watch`)

One command indexes a folder (a code base, an Obsidian vault, a notes directory) and keeps it searchable while you edit:

```bash
uvx --from "ragsql[mcp,local]" ragsql mcp --watch ./notes --db ./notes.duckdb --provider local
```

- **On start** every indexable file under the folder is ingested into the collection `files` (`--collection` to rename). Files deleted while the server was stopped are removed. With `--db`, a restart re-embeds only changed chunks (#79), so it is quick.
- **While running** the folder is scanned every second (`--poll-interval`). New and edited files are re-ingested once they stop changing, and deleted or renamed ones are updated, so an edit is searchable within about two seconds. The first sync runs in the background, so the tools answer from the start.
- **What is indexed:** text and code (`.md`, `.txt`, `.rst`, `.html`, `.jsonl`, `.pdf` with the `pdf` extra, `.docx`/`.pptx`/`.xlsx`, and common source files). `.gitignore` files are respected, and a default list is skipped: `.git`, `node_modules`, virtualenvs, caches, `dist`/`build`/`target`, `.obsidian`, lock files and `.duckdb` files.
- **Errors:** a file that cannot be read is reported once on stderr and skipped until it changes; the watcher keeps going.
- **The embedder** is chosen with `--provider` as usual. `local` gives semantic search with no server; the default `mock` only matches words, and the server says so on start.
- With `--watch`, `INGEST` paths in `execute` resolve against the watched folder, and `search` defaults to its collection.

### Claude Code

Run this in your project folder; Claude Code starts the server there:

```bash
claude mcp add ragsql -- uvx --from "ragsql[mcp]" ragsql mcp --db ./ragsql.duckdb
```

Or let it index and follow the project itself:

```bash
claude mcp add ragsql -- uvx --from "ragsql[mcp,local]" ragsql mcp --watch . --db ./.ragsql.duckdb --provider local
```

### Cursor (`.cursor/mcp.json`) & Claude Desktop, watching a folder

`--watch` takes the folder explicitly, so no working directory or clone is needed. Replace `/path/to/notes` with the folder to index (an Obsidian vault works as is):

```json
{
  "mcpServers": {
    "ragsql": {
      "command": "uvx",
      "args": [
        "--from", "ragsql[mcp,local]",
        "ragsql", "mcp",
        "--watch", "/path/to/notes",
        "--db", "/path/to/notes/.ragsql.duckdb",
        "--provider", "local"
      ]
    }
  }
}
```

### Antigravity (`~/.gemini/config/mcp_config.json`) & Claude Desktop

These clients don't let you pick the working directory, so run from a clone and replace `/path/to/ragsql` with its folder:

```json
{
  "mcpServers": {
    "ragsql": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/ragsql",
        "run",
        "--extra",
        "mcp",
        "ragsql",
        "mcp",
        "--db",
        "./ragsql.duckdb",
        "--provider",
        "ollama"
      ]
    }
  }
}
```

Supported CLI & MCP flags:
- `--db <path>`: Persist collections to a local `.duckdb` file (default `:memory:`).
- `--provider mock|openai|ollama|local`: Choose offline deterministic mock (default), OpenAI (`OPENAI_API_KEY` env var), local Ollama (`http://localhost:11434/v1`), or in-process embeddings (`local`, needs the `local` extra).
- `--watch <dir>` / `--collection <name>` / `--poll-interval <seconds>`: With `mcp`, index a folder and keep it in sync (see above).
- `--embed-model <name>` / `--llm-model <name>`: Override default embedding or LLM model names.
- `--reranker mock|cohere|jina` / `--rerank-model <name>`: Choose the reranker (default offline `mock`; `cohere`/`jina` read `COHERE_API_KEY`/`JINA_API_KEY`) and override its default model.
- `--allow-outside-root`: Allow `INGEST` to read files outside the working directory (off by default).
- `--no-optimize`: Disable the rule-based optimizer.

---

## Web UI (`ragsql ui`)

A local page for tuning retrieval: run queries, compare two variants side by side, and read `EXPLAIN ANALYZE` as a pipeline. It uses only the standard library and one HTML file shipped in the package, so it needs no extra and works offline.

```bash
ragsql ui --db ./kb.duckdb          # opens http://127.0.0.1:8765/
ragsql ui --demo                    # try it on the sample handbook from `ragsql demo`
```

- **Query:** results show source, score and content with the query's terms highlighted. Click a row for its score breakdown: vector score, BM25 score, fused retrieval score, and its rank before and after `RERANK`.
- **EXPLAIN ANALYZE:** the plan steps with row counts and timings, the optimizer rules applied, the backend path and the backend SQL.
- **Compare:** two queries side by side, with each row's rank change marked. Built-in examples include weighted vs RRF fusion, and with vs without `EXPAND WINDOW`.
- **Sidebar:** collections with their metadata keys, examples, and a history kept in the browser.
- **Safe by default:**
  - It listens on 127.0.0.1 only, and API calls need a custom header and a localhost `Host`, so other web pages cannot drive it.
  - It is read-only: `INGEST`, `DELETE`, `DROP` and vector index changes are refused unless you start it with `--allow-writes`. A plain `EXPLAIN` of them is allowed, because it only previews.
- **Fresh runs:** each run clears the semantic cache first, so the full pipeline is always shown.
- **Flags:** `--port` (default 8765, `0` for any free port) and `--no-browser`.

The breakdown is also available from Python: `engine.execute(sql, debug=True)` fills `QueryResult.score_details`, one `ScoreDetail` per row. It runs extra component searches, so it is meant for inspection, not production queries. Without `debug`, results are unchanged and `score_details` is `None`.

---

## `EXPLAIN ANALYZE` Example

From `uv run ragsql -f examples/demo.sql` (timings vary per run):

```sql
EXPLAIN ANALYZE
SELECT chunk_id, source, content, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
LIMIT 10
RERANK TOP 2;
```

```text
=== EXPLAIN ANALYZE (optimizer=ON) ===
Applied Rules: metadata_prefilter_pushdown, semantic_cache_lookup, adaptive_rerank
Backend SQL:   SELECT chunk_id, doc_id, source, content, metadata, list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS vec_score, bm25_len FROM "col_company_docs" WHERE (json_type(metadata, '$.category') IN ('VARCHAR') AND (json_extract_string(metadata, '$.category') COLLATE "binary") = ?)
Backend path:  single scan (rows=4 <= 500)
Steps:
  1. SemanticCacheLookup: MISS [0.001 ms]
  2. EmbedQuery: kind=hybrid [rows: 1->1 | 0.111 ms]
  3. BackendRetrieval: collection=company_docs, search=hybrid, filter_mode=prefilter, limit=10 [rows: 4 | 0.967 ms]
  4. AdaptiveRerank: skipped (top-1 relative gap 0.834 >= 0.15) [rows: 4->2 | 0.002 ms]
  5. Project: columns=['chunk_id', 'source', 'content', 'score'] [rows: 2->2 | 0.006 ms]
Total Time: 1.117 ms
```

This four-row demo uses a single scan. On larger collections the backend can use late materialization, fetching full rows only for the winning candidates (#44).

Plain `EXPLAIN` shows the plan without running it. Execution order is `WHERE` → `LIMIT` (candidates by score) → `RERANK` → `EXPAND WINDOW` → `ORDER BY` → `SELECT`:

```bash
uv run ragsql -c "INGEST FROM 'examples/sample_docs/*.md' INTO company_docs; EXPLAIN SELECT chunk_id, source FROM company_docs WHERE content KEYWORD MATCH '재택근무' ORDER BY source ASC LIMIT 3 RERANK TOP 2;"
```

```text
=== EXPLAIN (optimizer=ON) ===
Applied Rules: semantic_cache_lookup, adaptive_rerank
Backend SQL:   SELECT chunk_id, doc_id, source, content, metadata, bm25_len FROM "col_company_docs"
Backend path:  single scan (rows=4 <= 500)
Steps:
  1. SemanticCacheLookup: exact query match
  2. BackendRetrieval: collection=company_docs, search=keyword, filter_mode=none, limit=3
  3. AdaptiveRerank: model=default, top_k=2
  4. OrderBy: source ASC
  5. Project: Format output columns
```

---

## Benchmark Results

Reproduce locally with:

```bash
uv run python benchmarks/run_eval.py
# real embeddings, e.g. a local Ollama:
uv run python benchmarks/run_eval.py --provider ollama --embed-model nomic-embed-text
```

Options: `--provider mock|ollama|openai` (default `mock`, fully offline), `--embed-model`, `--base-url`, `--reranker mock|cohere|jina`, `--rerank-model`, `--distractors N` (distractor chunks per category, default 38). `RerankSkips` counts adaptive skips. `run_hard_eval.py` explicitly enables adaptive skipping for the optimizer comparison.

Measured on a 200-chunk synthetic corpus across 5 categories (10 evaluation queries, embedded DuckDB, offline Mock providers). Latencies are from a single run on one machine and vary between runs; with 10 queries per pass, p95 is effectively the slowest query.

### 1. Retrieval Strategy Comparison (Top-3, `optimizer=OFF`)

| Strategy | Recall@3 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: |
| Vector Only (`SIMILAR TO`) | 1.00 | 1.00 | 0.92 ms |
| Vector Only + `CREATE VECTOR INDEX` | 1.00 | 1.00 | 1.24 ms |
| BM25 Only (`KEYWORD MATCH`) | 1.00 | 1.00 | 0.87 ms |
| Hybrid (0.6 Vec + 0.4 BM25) | 1.00 | 1.00 | 1.20 ms |
| Hybrid + Rerank (`TOP 3`) | 1.00 | 1.00 | 1.31 ms |

### 2a. Cold Queries: Optimizer OFF vs ON (Metadata Filter + Hybrid + Rerank, `LIMIT 20` in both modes)

Each mode runs the 10 distinct queries once on its own fresh engine, so the semantic cache never hits (the run asserts 0 cache hits). Both modes rerank the same 20 candidates, so the difference is only prefilter pushdown and adaptive reranking.

| Mode | Recall@3 | MRR | Avg Latency | p95 Latency | Cache Hits | Adaptive Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimizer OFF** | 1.00 | 1.00 | 1.21 ms | 1.29 ms | 0 | 0 |
| **Optimizer ON** | 1.00 | 1.00 | **1.11 ms** | 1.21 ms | 0 | 10 |

### 2b. Warm Repeated Workload: Optimizer ON, same 10 queries twice

| Pass | Recall@3 | MRR | Avg Latency | p95 Latency | Cache Hits | Adaptive Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pass 1 (cold) | 1.00 | 1.00 | 1.11 ms | 1.16 ms | 0 | 10 |
| Pass 2 (warm) | 1.00 | 1.00 | **0.09 ms** | 0.10 ms | 10 | 0 |

> **Result**: on cold queries the optimizer is **1.08x faster**; repeated queries are served from the semantic cache **12.71x faster**. The cold gap is small on 200 chunks: prefilter pushdown saves little on so few rows, and late materialization (#44, #45) runs two SQL statements where the postfilter runs one. Recall@3 and MRR are unchanged on this corpus. This is a synthetic corpus with a mock embedder and reranker, so Recall and latency with real embedding/LLM models will differ (cache hits can also avoid remote reranker or LLM calls).

### 2c. Hard-Negative Evaluation (`run_hard_eval.py`)

`run_eval.py` saturates (Recall@3 = 1.00 for every strategy), so it cannot tell strategies apart. `run_hard_eval.py` is a harder set: 28 queries over 227 chunks in four buckets (`code_year`: near-duplicate years and error codes, `paraphrase`: no shared keywords, `hard_negative`: keyword-stuffed decoys, `multi_chunk`: 2–3 relevant chunks), scored with Recall@1/3/5, MRR@5 and NDCG@5. It takes the same `--provider` / `--reranker` options as `run_eval.py`, plus `--json-out PATH`.

```bash
uv run python benchmarks/run_hard_eval.py
uv run python benchmarks/run_hard_eval.py --json-out hard_eval.json
```

Strategy comparison (no filter, `optimizer=OFF`), **Overall excl. paraphrase** (22 queries):

| Strategy | R@1 | R@3 | R@5 | MRR@5 | NDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vector (`SIMILAR TO`) | 0.57 | 0.86 | 0.88 | 0.79 | 0.78 |
| BM25 (`KEYWORD MATCH`) | 0.67 | 0.86 | 0.86 | 0.86 | 0.82 |
| Hybrid (0.6/0.4) | 0.63 | 0.89 | 0.89 | 0.83 | 0.81 |
| Hybrid + Rerank (`TOP 5`) | **0.77** | 0.86 | 0.86 | **0.91** | **0.85** |

Cold queries, Optimizer OFF vs ON (category filter + Hybrid + `RERANK TOP 5`, `LIMIT 20` in both, all 28 queries). Both modes retrieve the same candidates and scores, so every quality delta comes from adaptive rerank skipping the reranker:

| Mode | R@1 | R@3 | MRR@5 | NDCG@5 | Avg Latency | Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimizer OFF** | 0.60 | 0.75 | 0.75 | 0.71 | 1.25 ms | 0 |
| **Optimizer ON** | 0.57 | 0.75 | 0.73 | 0.70 | **1.17 ms** (1.07x) | 21 / 28 (75%) |

> **Result**: the reranker lifts Recall@1 from 0.57–0.67 to 0.77, mostly in the `hard_negative` bucket (0.50–0.75 → 1.00). The optimizer's adaptive rerank skips 75% of reranker calls for **ΔRecall@1 −0.036** (one query: a keyword-stuffed decoy leads by more than the 15% gap, so the reranker that would have fixed it is skipped) and ΔRecall@3 0. These are mock providers (lexical feature hashing and overlap). The `paraphrase` bucket needs a semantic embedder or reranker, so it is excluded from the overall row above; `code_year` saturates at 1.00 because exact-token hashing tells `2025년`/`2026년` apart. Both buckets are meant for real embedders and rerankers (`--provider ollama|openai`, `--reranker cohere|jina`).

With real embeddings: `--provider local` (default `google/embeddinggemma-300m`, mock reranker), against the mock embedder. All 28 queries; the last column is the `paraphrase` bucket alone:

```bash
pip install "ragsql[local]"
uv run python benchmarks/run_hard_eval.py --provider local
```

| Strategy | Embedder | R@1 | R@3 | MRR@5 | NDCG@5 | Paraphrase MRR@5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Vector (`SIMILAR TO`) | mock | 0.45 | 0.71 | 0.64 | 0.65 | 0.12 |
| Vector (`SIMILAR TO`) | **local** | **0.70** | **0.91** | **0.91** | **0.87** | **0.58** |
| Hybrid (0.6/0.4) | mock | 0.49 | 0.73 | 0.67 | 0.66 | 0.08 |
| Hybrid (0.6/0.4) | **local** | 0.60 | 0.86 | 0.82 | 0.79 | 0.42 |

- **Same scores as Ollama:** Ollama's `embeddinggemma` gives the same numbers (vector MRR@5 0.911), with no server.
- **Hybrid scores below vector here:** with a semantic embedder, the BM25 share pulls keyword-stuffed decoys back up. The weights were tuned on the mock.
- **Model choice:** candidate models are compared in [#81](https://github.com/jinwoo1125/ragsql/issues/81).
- **Install and download size** (macOS arm64, Python 3.12):
  - the core install is about 51 MB, and `ragsql[local]` makes it about 207 MB (ONNX Runtime, tokenizers, NumPy, no PyTorch);
  - the model is downloaded once, about 1.2 GB;
  - each query embedding takes about 6 ms on CPU.

### 2d. Answer Quality with a Local LLM (`run_answer_eval.py`)

The retrieval tables above score which chunks come back. `run_answer_eval.py` scores the answer: it asks the same 28 questions as `run_hard_eval.py` through `ASK ... WITH CONTEXT (SELECT ...)`, with the same 227-chunk corpus, and checks whether the answer states the gold facts (rule-based, no LLM judge). Each question is answered under eight conditions on identical documents, so the effect of RAGSQL is a difference, not a guess. Every retrieval condition uses the same `category = ...` filter.

```bash
uv run python benchmarks/run_answer_eval.py --provider ollama --embed-model embeddinggemma --llm-model qwen3:8b
```

Fact recall (share of gold facts found in the answer), embeddings `embeddinggemma`, mock reranker, one run per model:

| Generator | A: no context | B: whole category | C: vector top 3 | D1: keyword | D2: hybrid | D3: hybrid RRF | D4: + rerank | D5: + `EXPAND WINDOW 1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| llama3.2:3b | 0.02 | 0.76 | 0.82 | 0.66 | 0.75 | 0.80 | 0.71 | 0.80 |
| mistral-nemo | 0.05 | 0.79 | 0.86 | 0.70 | 0.85 | 0.84 | 0.82 | **0.89** |
| gpt-oss:20b | 0.04 | 0.85 | 0.85 | 0.77 | 0.81 | 0.85 | 0.82 | **0.90** |
| qwen3:8b | 0.03 | **0.95** | 0.90 | 0.77 | 0.88 | 0.88 | 0.86 | 0.93 |

Cost and the `multi_chunk` bucket (answers that span 2–3 chunks):

| Generator | Latency B → D2 | `multi_chunk` D4 → D5 | Refusals on 8 unanswerable questions (B / D5) |
| :--- | :---: | :---: | :---: |
| llama3.2:3b | 0.66 s → 0.50 s | 0.25 → 0.65 | 0.50 / 0.50 |
| mistral-nemo | 2.0 s → 1.2 s | 0.32 → 0.65 | 0.62 / 0.50 |
| gpt-oss:20b | 5.2 s → 4.7 s | 0.50 → 0.85 | 1.00 / 0.88 |
| qwen3:8b | 10.9 s → 8.4 s | 0.50 → 0.85 | 1.00 / 1.00 |

> **Result**: without context the models answer almost nothing (0.02–0.05), because the facts are in a private synthetic corpus. Retrieving 3 chunks matches handing over the whole category (B, 17x more text) within noise, and is faster. `EXPAND WINDOW 1` is what recovers `multi_chunk` answers (+0.33 to +0.40 for every model above) and is the best retrieval condition for three of the four. `KEYWORD MATCH` alone is the weakest (it finds none of the `paraphrase` questions for llama3.2:3b) and `D2`/`D3` are indistinguishable. Whether a model says "not in the documents" depends more on the model family than on its size, and the refusal check is a keyword heuristic over only 8 questions. With 28 questions and one run, differences of about 0.05 are noise. Results for all ten local models are in #55.

### 2e. Fusion with Real Embeddings and a Cross-Encoder

Ollama embeddings, default weighted fusion (0.7 vector / 0.3 BM25), RRF with `rrf_k = 60`, and a BGE v2 M3 cross-encoder on the top 20 candidates. Scores are MRR@5. The reranked columns always run the cross-encoder.

| Query set | Embedder | Vector | BM25 | Weighted | RRF | Weighted + rerank | RRF + rerank |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hard negatives (28) | embeddinggemma | 0.91 | 0.69 | 0.84 | 0.85 | 0.91 | 0.91 |
| Korean (103) | embeddinggemma | 0.69 | 0.88 | 0.87 | 0.81 | 0.96 | 0.93 |
| Docs (31) | embeddinggemma | 0.68 | 0.67 | 0.79 | 0.76 | 0.87 | 0.87 |
| Hard negatives (28) | nomic-embed-text | 0.53 | 0.69 | 0.70 | 0.63 | 0.82 | 0.82 |
| Korean (103) | nomic-embed-text | 0.12 | 0.88 | 0.86 | 0.44 | 0.97 | 0.92 |
| Docs (31) | nomic-embed-text | 0.46 | 0.67 | 0.72 | 0.54 | 0.82 | 0.73 |

Weighted fusion remains the default. RRF helped on the embeddinggemma hard set, but lost ground on Korean and docs, especially when the vector retriever was weak. The benchmark used raw input for nomic-embed-text, matching the current provider. On four of six weighted-fusion runs, the adaptive 15% margin lost 0.04–0.07 Recall@1 against always reranking. At 50k chunks, the HNSW/BM25 top-50 union covered 99.5–100% of the exact top 10, but fusing over the union achieved 0.793–0.858 Recall@10 and candidate fetch was slower than exact hybrid with filters. [Full results and method (#74)](https://github.com/jinwoo1125/ragsql/issues/74#issuecomment-7880041929).

### 2f. Semantic Cache Calibration

40 paraphrase pairs and 40 hard-negative pairs (20 numeric/code and 20 semantic). The 0.95 columns show false-positive rates before the token guard. All observed hard-negative similarities stayed below 0.99 across the four embedders. Both thresholds yielded zero paraphrase hits in this set.

| Embedder | Numeric/code FP at 0.95 | Semantic FP at 0.95 | Hard-negative FP at 0.99 |
| :--- | ---: | ---: | ---: |
| embeddinggemma | 5% | 0% | 0% |
| nomic-embed-text (raw input) | 5% | 35% | 0% |
| mxbai-embed-large | 5% | 15% | 0% |
| bge-m3 | 0% | 5% | 0% |

The new default is 0.99 with the numeric/code guard, which also applies when you override the threshold. [Full results and method (#77)](https://github.com/jinwoo1125/ragsql/issues/77#issuecomment-7880042203).

### 2g. Structure-Aware Chunking and Korean BM25

Hybrid search with `embeddinggemma-300m`. Docs are the v0.10.0 READMEs and SQL spec (31 queries). The synthetic Korean handbook has shared headings across policies (100 queries).

| Corpus | Chunk options | Recall@1 | Recall@3 | MRR@5 |
| :--- | :--- | ---: | ---: | ---: |
| Docs | default size | 0.68 | 0.90 | 0.79 |
| Docs | Markdown + title | 0.90 | 0.97 | 0.92 |
| Korean handbook | default size | 0.70 | 0.80 | 0.76 |
| Korean handbook | size + title | 0.86 | 1.00 | 0.93 |

On the handbook's context queries, heading splits without a prefix scored 0.00 Recall@1. Structure-aware chunking stays opt-in. These measurements cover retrieval. [Full results and method (#80)](https://github.com/jinwoo1125/ragsql/issues/80#issuecomment-7877261751).

On 103 Korean queries over 445 chunks, the Hangul-bigram tokenizer (T0) remains the default. The bigram-only variant saved 17% of postings and gained 0.02 keyword MRR@5, within measurement noise, with no hybrid gain. [Full results and method (#73)](https://github.com/jinwoo1125/ragsql/issues/73#issuecomment-7877341099).

| Tokenizer | Keyword R@3 | Keyword MRR@5 | Hybrid R@3 | Hybrid MRR@5 | Postings |
| :--- | ---: | ---: | ---: | ---: | ---: |
| T0 (default) | 0.97 | 0.88 | 0.95 | 0.87 | 23,819 |
| T2 (Hangul bigrams only) | 0.98 | 0.90 | 0.95 | 0.87 | 19,754 |

### 2h. Semantic exclusion

On 50,000 embeddinggemma vectors, one exclusion increased embedding-inclusive P95 from 12.82 ms to 22.86 ms (1.78×). Recall@10 against exact exclusion was 0.996. [Benchmark details](https://github.com/jinwoo1125/ragsql/issues/112#issuecomment-7891970220).

### 3. Scale Benchmark

```bash
uv run python benchmarks/run_scale.py            # ~1 minute, offline, mock providers
uv run python benchmarks/run_scale.py --sizes 1000,5000 --repeats 5 --no-profile
```

Measured on **Apple M6 (12 cores), 24 GB RAM, macOS (Darwin 27.2), Python 3.12.16, DuckDB 2.0.1**, single run. The corpus is `run_eval.py`'s, grown with more distractors. Each cell is 30 queries (the 10 evaluation queries x 3) with `LIMIT 20` and `optimize=False`, so the semantic cache never hits. Under `optimize=False` a metadata filter (`category = ...`, about 1/5 of rows) is a **postfilter**: every row is fetched and then filtered in Python. The last column runs the optimizer's **prefilter** plan straight on the backend (filter in the DuckDB `WHERE`; no parse, query embedding or cache), so it is not directly comparable with the `Engine.execute` columns.

| Chunks | Mock embed | Upsert |
| ---: | ---: | ---: |
| 1,000 | 0.03 s | 0.20 s |
| 10,000 | 0.26 s | 1.72 s |
| 50,000 | 1.34 s | 8.94 s |

| Chunks | Search | No filter avg / p95 | Postfilter avg / p95 | Backend prefilter avg / p95 |
| ---: | :--- | ---: | ---: | ---: |
| 1,000 | `SIMILAR TO` | 1.2 / 1.3 ms | 2.3 / 2.6 ms | 0.9 / 1.0 ms |
| 1,000 | `KEYWORD MATCH` | 1.1 / 1.7 ms | 2.2 / 2.5 ms | 1.1 / 1.4 ms |
| 1,000 | `HYBRID MATCH` | 1.8 / 2.4 ms | 3.0 / 3.2 ms | 1.4 / 1.6 ms |
| 10,000 | `SIMILAR TO` | 4.5 / 4.9 ms | 18.5 / 21.2 ms | 2.9 / 3.2 ms |
| 10,000 | `KEYWORD MATCH` | 4.0 / 8.1 ms | 16.7 / 19.3 ms | 2.7 / 4.0 ms |
| 10,000 | `HYBRID MATCH` | 8.7 / 12.8 ms | 21.1 / 23.7 ms | 4.5 / 5.8 ms |
| 50,000 | `SIMILAR TO` | 17.6 / 17.9 ms | 93.9 / 105.2 ms | 10.4 / 10.7 ms |
| 50,000 | `KEYWORD MATCH` | 15.6 / 37.2 ms | 89.1 / 94.7 ms | 9.3 / 13.7 ms |
| 50,000 | `HYBRID MATCH` | 38.8 / 60.7 ms | 107.2 / 149.5 ms | 17.7 / 22.4 ms |

A query whose terms appear in every distractor (`정기 회의 일정 공유`) makes BM25 score almost the whole collection, so it is the worst case for the postings lookup:

| Chunks | Search | No filter avg / p95 | Postfilter avg / p95 |
| ---: | :--- | ---: | ---: |
| 1,000 | `KEYWORD MATCH` | 2.6 / 3.1 ms | 2.6 / 2.7 ms |
| 1,000 | `HYBRID MATCH` | 3.3 / 3.4 ms | 3.4 / 3.5 ms |
| 10,000 | `KEYWORD MATCH` | 16.8 / 17.2 ms | 19.7 / 22.1 ms |
| 10,000 | `HYBRID MATCH` | 21.7 / 22.1 ms | 26.1 / 38.1 ms |
| 50,000 | `KEYWORD MATCH` | 88.6 / 100.3 ms | 103.6 / 110.2 ms |
| 50,000 | `HYBRID MATCH` | 112.1 / 124.4 ms | 118.4 / 127.6 ms |

#### Vector index (`CREATE VECTOR INDEX`)

`CREATE VECTOR INDEX ON <collection>` (#12) turns on an approximate HNSW index (DuckDB's `vss` extension, installed on first use) for `SIMILAR TO` with a candidate limit (`LIMIT`, or the optimizer's 20 candidates for `RERANK` without `LIMIT`).
- **How it works.** The HNSW index finds the candidates. They are then rescored with the same cosine as exact search, so scores and tie order match. Only which rows make the top k is approximate.
- **Filters (#61, #66).** Filtered searches use the index too. The in-memory index table copies `doc_id`, `source` and `metadata`, so the filter is evaluated by the same rules as exact search. Each search picks one of three paths from the filter's selectivity, estimated on a fixed 2,000-row sample that is redrawn after `INGEST` and `DELETE`:
  - **Over-fetch** when estimated selectivity is at least 7.5% by default. An unfiltered index search returns about 2k / selectivity candidates (at most 2,000), and the filter keeps the best k of them.
  - **Exact search** below 7.5% by default. It scans the in-memory index table in `FLOAT` and rescores in `DOUBLE` every row within `FLOAT`'s error of the k-th score. Rows, scores and tie order match the `DOUBLE` scan (#72). Set `hnsw_float_exact_scan=False` to use the `DOUBLE` scan directly.
  - **Filtered HNSW** can be selected for its own range by lowering `hnsw_filtered_min_selectivity` below `hnsw_overfetch_min_selectivity`. It applies the predicate inside the index search when the predicate reads at most one shadow column (#104).
  - An over-fetch that finds fewer than k rows reruns exactly by default. Filters whose rows lie far from the query often need this rerun. `EXPLAIN` shows the initial path and its estimate, e.g. `hnsw over-fetch (approximate, selectivity~0.200, candidates=100, rows=N)`.
- **Typed filter columns (#70).** The in-memory index table also copies up to 16 metadata keys (`hnsw_typed_filter_keys`) into typed columns, chosen when it is built: the keys found in most rows, each typed as its most common JSON type. Filters on the index table compare those columns instead of parsing JSON, with the same results: a row whose value is missing, null or of another type fails, as before. On 50k real embeddings a 1% filter went from 15 to 1.5 ms, filtered HNSW and over-fetch got 30-53% faster, and the build time did not change. Each key costs about 8 bytes per row in memory. Nothing is written to the `.duckdb` file.
- **What stays exact.** Filters on `content`, postfilters (`optimize=False`), `KEYWORD MATCH`, `HYBRID MATCH`, and searches that read every row (no `LIMIT` and no `RERANK`) keep the exact paths.
- **Storage.** The index is not written to the `.duckdb` file, because DuckDB's HNSW persistence is experimental. It is rebuilt in memory on the first search after a reopen.
- **Tuning.** `CostConfig(hnsw_ef_search=256)` sets the search breadth. DuckDB's default is 64, but 256 lifted recall@10 on hard random vectors from 0.70 to 0.96 for about 10% more time. `hnsw_overfetch_min_selectivity` and `hnsw_filtered_min_selectivity` both default to 0.075, with `hnsw_overfetch_max_candidates=2000`. A threshold above 1 disables initial routing to that path. Set `hnsw_overfetch_fallback="filtered"` to try filtered HNSW before the exact rerun for eligible filters.

Real embeddings: `embeddinggemma` (768-dim), 10,000 docstring chunks from installed Python packages, and 50 held-out chunks as queries, backend only. `benchmarks/run_vector_index.py --rows 10000` runs the same comparison. Latency is from a run with nothing else on the machine; a run while Ollama was still busy gave 34 / 8.5 ms, the same ratio of about 4×.

| Rows | Exact `SIMILAR TO` | HNSW | recall@10 / @20 | Same top-1 | Index build |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | – | – | 1.000 / 1.000 | 100% | 0.19 s |
| 10,000 | 7.0 ms | 1.7 ms | 0.997 / 0.998 | ≥ 99.6% | 0.4 s |

Filtered searches (#61, #66, #68, #70, #72), measured with `benchmarks/run_vector_index.py` (v0.10.0): `embeddinggemma` (768-dim), 50,000 docstring chunks, 50 held-out queries × 3 repeats, `LIMIT 10`, backend only. Index build 2.4 s, and an unfiltered search takes 1.8 ms against 26.8 ms exact (recall@10 0.998). Two kinds of filter:
- **Random:** each chunk has `bucket = i % 100`, so `bucket < 20` keeps 20% of the rows regardless of meaning.
- **Correlated:** each chunk is labelled with its most similar of 5, 20 or 100 anchor chunks. "Same" keeps the query's own cluster and "far" its least similar one. The rows kept are the mean over queries.

Each cell is average latency / recall@10. "Exact" is the `DOUBLE` scan without the index. "Auto" is the default, with the path it took; the last two columns force one path through `CostConfig`. The last column is v0.9.0's "Auto" for comparison.

| Filter | Condition | Rows kept | Exact | Auto | Filtered HNSW | Over-fetch | v0.9.0 Auto |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bucket < 50` | random | 50% | 24.9 ms | 2.8 ms / 0.998 (over-fetch) | 4.1 ms / 1.000 | 2.8 ms / 0.998 | 4.5 ms |
| `bucket < 20` | random | 20% | 19.2 ms | 2.5 ms / 0.998 (over-fetch) | 4.1 ms / 1.000 | 2.5 ms / 0.998 | 4.0 ms |
| `bucket < 10` | random | 10% | 17.6 ms | 2.6 ms / 0.996 (over-fetch) | 5.0 ms / 1.000 | 2.7 ms / 0.996 | 5.0 ms |
| `bucket < 5` | random | 5% | 16.6 ms | 3.3 ms / 0.994 (over-fetch) | 6.6 ms / 1.000 | 3.0 ms / 0.994 | 6.6 ms |
| `bucket < 3` | random | 3% | 16.1 ms | 8.6 ms / 1.000 (filtered) | 8.5 ms / 1.000 | 3.3 ms / 0.996 | 14.7 ms |
| `bucket < 1` | random | 1% | 16.1 ms | **1.5 ms / 1.000 (exact)** | 13.8 ms / 1.000 | 6.1 ms / 1.000 | 16.5 ms |
| 5 clusters | same | 21.6% | 20.1 ms | 3.0 ms / 0.994 (over-fetch) | 4.4 ms / 1.000 | 3.1 ms / 0.994 | 4.6 ms |
| 5 clusters | far | 17.7% | 19.2 ms | 9.2 ms / 1.000 (over-fetch → filtered rerun) | 7.7 ms / 1.000 | 9.0 ms / 1.000 | 20.5 ms |
| 20 clusters | same | 12.9% | 18.5 ms | 2.8 ms / 0.998 (mostly over-fetch) | 4.0 ms / 1.000 | 2.9 ms / 0.998 | 6.1 ms |
| 20 clusters | far | 1.7% | 16.6 ms | 4.3 ms / 1.000 (mostly exact) | 15.2 ms / 1.000 | 19.6 ms / 1.000 | 18.0 ms |
| 100 clusters | same | 1.4% | 16.3 ms | 1.9 ms / 1.000 (mostly exact) | 5.3 ms / 0.998 | 5.7 ms / 0.998 | 15.7 ms |
| 100 clusters | far | 0.4% | 15.8 ms | 1.6 ms / 1.000 (mostly exact) | 16.8 ms / 1.000 | 22.4 ms / 1.000 | 16.3 ms |

- **v0.10.0 improvements.** The exact scan with typed columns and DOUBLE rescoring took 1.5–4.3 ms versus 16–18 ms for the unindexed exact path (#72, #70). Typed columns also sped up both indexed paths by 1.4–2×. The filtered fallback in that release reduced the far-cluster search above from 20.5 to 9.2 ms (#68).
- **Current calibration.** Multi-column filters use over-fetch or exact search. In a new 50k sweep, exact was fastest through 5% for random, near and far filters. At 10% and 20%, over-fetch was faster for random and near filters. Switching short over-fetches to exact lowered P95 from 18.41 to 7.14 ms for the 10% far filter in a same-graph comparison. [Multi-column routing (#104)](https://github.com/jinwoo1125/ragsql/issues/104), [calibration data (#69)](https://github.com/jinwoo1125/ragsql/issues/69#issuecomment-7882954934).
- **Index build is not deterministic:** recall moves by about ±0.005 between runs, for filtered HNSW and unfiltered search alike.

`run_scale.py` prints the same comparison on its mock corpus. The mock embedder's sparse hash vectors are a hard case for HNSW: most pairs have cosine 0, so the graph has little to follow. There, recall falls from 0.98 at 1k to 0.16 at 50k, measured tie-aware. Use the index with real embeddings. `run_eval.py` keeps Recall@3 and MRR at 1.00 with the index on.

Where the time goes at 50k (one `cProfile`d query per row, share of `Engine.execute`; the profiler inflates Python relative to C):

| Search | Filter | DuckDB fetch | Result build (`_row_to_hit` + `replace`) | Postfilter | BM25 (Python) | Other |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `SIMILAR TO` | none | 97% | <1% | – | – | 3% |
| `SIMILAR TO` | postfilter | 14% | 51% | 25% | – | 10% |
| `KEYWORD MATCH` | none | 46% | <1% | – | 13% | 41% |
| `KEYWORD MATCH` | postfilter | 13% | 53% | 26% | <1% | 8% |
| `HYBRID MATCH` | none | 56% | <1% | – | 5% | 39% |
| `HYBRID MATCH` | postfilter | 16% | 49% | 24% | <1% | 11% |

> **Result**: latency grows linearly with the collection, but the per-query work keeps shrinking. #26 builds a `SearchHit` only for the top-k candidates, and #28 stores BM25 postings at upsert instead of re-tokenizing every candidate on every query (scores are bit-identical). #43 pushes the `SIMILAR TO` sort and `LIMIT` into DuckDB, and #44 (late materialization) has `KEYWORD MATCH` / `HYBRID MATCH` scan only `chunk_id`, the cosine score and the token count, then fetch full rows for the top k alone; both return exactly the rows of a full scan. At 50k without a filter, `SIMILAR TO` / `KEYWORD MATCH` / `HYBRID MATCH` went from 118 / 383 / 395 ms (#24) to 33 / 33 / 48 ms (#28) and now **18 / 16 / 39 ms** (#43: `SIMILAR TO` 31 → 18 ms; #44: `KEYWORD MATCH` / `HYBRID MATCH` 32 / 47 → 16 / 39 ms). The backend prefilter went from 15 / 13 / 23 ms to 10 / 9 / 18 ms, and the common-term query from 311 / 323 ms (#24) to 89 / 112 ms. Upsert is about 20% slower than before #28 (7.6 s → 8.9 s at 50k) because it writes the postings. A `.duckdb` file created before #28 keeps working: BM25 falls back to re-tokenizing until the next upsert into that collection builds its postings. What remains: the DuckDB scan with cosine scoring is now nearly all of `SIMILAR TO` (97% at 50k); a postfilter (`optimize=False`) still builds a hit for every row because the in-memory predicate needs one; and at 1k the backend prefilter pays a small fixed cost (0.6 / 0.9 / 1.3 → 0.9 / 1.1 / 1.4 ms) for the pushed-down sort and the extra statement, which ~200 rows do not pay back. Since #59 the DuckDB backend takes a single full scan instead when the collection has at most 500 rows (`CostConfig(single_scan_max_rows=500)`, a crossover measured with mock providers). The rows are the same, small collections get 3-40% faster backend queries, and collections above 500 rows run exactly as before. `EXPLAIN` shows the choice as `Backend path`. Other size- and selectivity-based choices are left to a future statistics-based optimizer.

Ran it with Ollama or another real model? Please share your numbers in the [Community Benchmarks thread (#17)](https://github.com/jinwoo1125/ragsql/issues/17).

#### 500k and 1M real embeddings

Apple M6, 24 GiB RAM, DuckDB 2.0.1 with six threads, and real 768-dimensional
embeddinggemma vectors. Search timings are for unfiltered `LIMIT 10`. Recall
uses exact DOUBLE search as the reference.

| Chunks | HNSW build | Peak RSS | P50 / P95 | Recall@10 |
| ---: | ---: | ---: | ---: | ---: |
| 500,000 | 72.78 s | 6.50 GiB | 3.01 / 7.39 ms | 0.9967 |
| 1,000,000 | 172.01 s | 7.29 GiB | 3.26 / 17.83 ms | 0.9967 |

Experimental disk persistence shortened clean opens, but all four indexed crash
recovery attempts aborted. RAGSQL rebuilds the HNSW index in memory after reopening.
Use the [vector index operations guide](docs/vector-index-operations.md) for the
scale measurements, persistence results, and manual rebuild procedure. [#75](https://github.com/jinwoo1125/ragsql/issues/75), [#86](https://github.com/jinwoo1125/ragsql/issues/86).

---

## Contributing & Issues

Contributions, bug reports, and feature ideas are very welcome!

1. **Open an Issue**: Found a bug, grammar edge case, or want to propose a new optimizer rule or backend (e.g., `pgvector`, Qdrant, PDF loader)? Feel free to open a GitHub Issue.
2. **Submit a Pull Request**:
   - Fork the repository and create a feature branch.
   - Keep changes focused and add unit tests for new behavior.
   - Make sure all checks pass before opening a PR:
     ```bash
     uv sync --extra dev
     uv run pytest
     uv run ruff check .
     uv run ruff format --check .
     ```
   - Never commit API keys, `.env` files, or local database files.

See [docs/spec.md](https://github.com/jinwoo1125/ragsql/blob/main/docs/spec.md) for the full RAGSQL v1.0.0 language specification and EBNF grammar.

---

## License

This project is licensed under the **MIT License**. See [LICENSE](https://github.com/jinwoo1125/ragsql/blob/main/LICENSE) for details.
You are free to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the software with attribution.
