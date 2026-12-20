# Changelog

## Unreleased

### Changed defaults

- Semantic cache matches for `SIMILAR TO` and `ASK` require cosine similarity of at least 0.99 and matching numeric and code tokens in order. An explicit `semantic_cache_threshold` still overrides the similarity threshold. ([#77](https://github.com/jinwoo1125/ragsql/issues/77))
- Real rerankers run without adaptive skipping by default. Enable it explicitly with `--adaptive-rerank` or `Engine(adaptive_rerank=True)`. The built-in mock keeps its existing default. ([#74](https://github.com/jinwoo1125/ragsql/issues/74))
- `INGEST ... SYNC` also prunes indexed documents matched by the glob that are now ignored. It keeps files on disk and indexed documents outside the pattern. Use `WITH (respect_gitignore = false)` to include ignored files. ([#83](https://github.com/jinwoo1125/ragsql/issues/83))
