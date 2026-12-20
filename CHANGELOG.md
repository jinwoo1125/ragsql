# Changelog

## 1.1.0

### Added

- Print the installed package version with `ragsql --version` or `ragsql -V`. ([#128](https://github.com/jinwoo1125/ragsql/pull/128))
- Add opt-in semantic exclusion to `SIMILAR TO` with one `content NOT SIMILAR TO` condition. The relative cosine margin defaults to zero. The engine embeds both texts in one batch and verifies the margin in DOUBLE. An undersized indexed shortlist triggers exact search. ([#129](https://github.com/jinwoo1125/ragsql/pull/129))
- Let `ASK` abstain below a caller-specified raw cosine threshold. The decision precedes reranking and generation and appears in `EXPLAIN ANALYZE`. Use `ABSTAIN BELOW` in SQL or `abstain_below=` in Python. ([#130](https://github.com/jinwoo1125/ragsql/pull/130))

### Benchmarks

- On 50,000 real embeddinggemma vectors, one exclusion raised embedding-inclusive P95 from 12.82 ms to 22.86 ms over 150 paired trials. Recall@10 against exact exclusion was 0.996. ([#112](https://github.com/jinwoo1125/ragsql/issues/112#issuecomment-7891970220))
- The filtered HNSW planner retains the 7.5% selectivity threshold and 2,000-candidate cap. The grouped HNSW experiments and context-policy benchmark are recorded in their issues. ([#123](https://github.com/jinwoo1125/ragsql/issues/123#issuecomment-7891429273), [#109](https://github.com/jinwoo1125/ragsql/issues/109#issuecomment-7891562453), [#113](https://github.com/jinwoo1125/ragsql/issues/113#issuecomment-7892163089))

## 1.0.0

### Added

- Search a collection with a regular DuckDB table using a pre-search semijoin. Project matched relation columns after top-k, and inspect the join in `EXPLAIN`. ([#78](https://github.com/jinwoo1125/ragsql/issues/78))
- Search multiple collections in one statement. `SIMILAR TO` merges raw cosine scores. Keyword and hybrid search use RRF across collection rankings. Vector and hybrid queries require a common embedding model and dimension. ([#78](https://github.com/jinwoo1125/ragsql/issues/78))
- Ingest CSV, Parquet, and DataFrames through Python and SQL. Explicit row IDs support repeatable upserts. Long cells reuse `CHUNK BY`, and `SYNC` removes stale rows in the requested scope. ([#125](https://github.com/jinwoo1125/ragsql/pull/125))
- Run SQL, ingestion and cache operations from async Python with `AsyncEngine`. The `ragsql[langchain]` and `ragsql[llamaindex]` extras expose native synchronous and asynchronous retrievers. ([#126](https://github.com/jinwoo1125/ragsql/pull/126))

### Changed defaults

- Indexed `SIMILAR TO` uses exact search below 7.5% estimated filter selectivity and HNSW over-fetch at or above 7.5%. A short over-fetch reruns exactly. `CostConfig` still allows filtered HNSW as an initial path or fallback. ([#69](https://github.com/jinwoo1125/ragsql/issues/69))

### Fixes

- Filters that read several shadow-table columns use over-fetch or exact search. `EXPLAIN` reports when the multi-column filter leads to an exact scan. ([#104](https://github.com/jinwoo1125/ragsql/issues/104))

### Vector index operations

- With real 768-dimensional embeddings, the 500k and 1M fixtures reached Recall@10 of 0.9967. HNSW build time was 72.78 s and 172.01 s respectively. Experimental DuckDB VSS persistence is disabled in RAGSQL. All four indexed crash-recovery attempts aborted in the persistence fixture. ([#75](https://github.com/jinwoo1125/ragsql/issues/75))
- Keep rebuilds manual. Mixed replacement and delete churn up to 20% held Recall@10 at 500k rows. The operating guide records how to measure drift and rebuild if latency or recall degrades. ([#86](https://github.com/jinwoo1125/ragsql/issues/86), [operating guide](docs/vector-index-operations.md))

## 0.11.0

### Changed defaults

- Semantic cache matches for `SIMILAR TO` and `ASK` require cosine similarity of at least 0.99 and matching numeric and code tokens in order. An explicit `semantic_cache_threshold` still overrides the similarity threshold. ([#77](https://github.com/jinwoo1125/ragsql/issues/77))
- Real rerankers run without adaptive skipping by default. Enable it explicitly with `--adaptive-rerank` or `Engine(adaptive_rerank=True)`. The built-in mock keeps its existing default. ([#74](https://github.com/jinwoo1125/ragsql/issues/74))
- `INGEST ... SYNC` also prunes indexed documents matched by the glob that are now ignored. It keeps files on disk and indexed documents outside the pattern. Use `WITH (respect_gitignore = false)` to include ignored files. ([#83](https://github.com/jinwoo1125/ragsql/issues/83))

### Added

- Load DOCX, PPTX and XLSX using the standard library. Include page, heading, slide, sheet, language and symbol metadata when the loader provides them. Report unreadable files and continue with the remaining files. Wildcard ingestion respects `.gitignore` and the default ignore list, and longer code blocks split at nested definitions in supported languages. ([#106](https://github.com/jinwoo1125/ragsql/pull/106))
- Opt in to heading-based Markdown chunking and title or path prefixes with `CHUNK BY (strategy = 'markdown', prefix = 'title' | 'path')`. Size-based chunking with no prefix remains the default. ([#107](https://github.com/jinwoo1125/ragsql/pull/107))

### Fixes

- Hardened SQL quoting, MCP access policy, UI request limits and HTTP provider handling. ([#115](https://github.com/jinwoo1125/ragsql/pull/115))
- Corrected chunking, symlink handling, Office parsing, code paths and Hangul normalization. ([#116](https://github.com/jinwoo1125/ragsql/pull/116))
- Improved watcher shutdown and retries, debug score details, collection checks, embedding reuse and DuckDB transaction safety. Duplicate `SELECT` output names now raise a plan error. Add `AS` aliases to give each column a unique name. ([#117](https://github.com/jinwoo1125/ragsql/pull/117))
- Fixed CLI EOF and CJK table output, UI comparison and metadata serialization, and leaderboard approval handling. CI verifies offline installation and the mock demo, and release publishing runs the test suite. ([#118](https://github.com/jinwoo1125/ragsql/pull/118))

### Benchmark results

- Real-embedding evaluation supports keeping weighted fusion as the default. The HNSW/BM25 candidate union had high top-10 coverage, but fusion over the union lowered recall and filtered candidate fetch was slower than exact hybrid search. `HYBRID MATCH` retains its existing retrieval path. ([#74](https://github.com/jinwoo1125/ragsql/issues/74#issuecomment-7882044983))
- On this project's Markdown docs, heading-based chunks with a title prefix improved hybrid Recall@1 from 0.68 to 0.90. On the Korean handbook, adding a title prefix to size-based chunks raised Recall@1 from 0.70 to 0.86. Both measure retrieval quality. ([#80](https://github.com/jinwoo1125/ragsql/issues/80#issuecomment-7877261751))
- The Korean BM25 tokenizer remains the default after a 103-query comparison. It reached keyword MRR@5 of 0.88 and hybrid Recall@3 of 0.95. ([#73](https://github.com/jinwoo1125/ragsql/issues/73#issuecomment-7877341099))
