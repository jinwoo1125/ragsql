# Changelog

## Unreleased

### Changed defaults

- Indexed `SIMILAR TO` uses exact search below 7.5% estimated filter selectivity and HNSW over-fetch at or above 7.5%. A short over-fetch reruns exactly. `CostConfig` still allows filtered HNSW as an initial path or fallback. ([#69](https://github.com/jinwoo1125/ragsql/issues/69))

### Fixes

- Filters that read several shadow-table columns use over-fetch or exact search. `EXPLAIN` reports when the multi-column filter leads to an exact scan. ([#104](https://github.com/jinwoo1125/ragsql/issues/104))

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
