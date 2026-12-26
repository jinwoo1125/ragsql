"""Unified RAGSQL execution engine with semantic caching, adaptive reranking, and EXPLAIN."""

from __future__ import annotations

import math
import os
import re
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from typing import Any, TypeAlias

from ragsql.ast import (
    AskStatement,
    ColumnExpr,
    ExplainStatement,
    IngestStatement,
    ScalarValue,
    ScoreExpr,
)
from ragsql.backends import ChunkRecord, CollectionInfo, DuckDBBackend, SearchHit, StorageBackend
from ragsql.backends.base import apply_per_group, order_hits
from ragsql.chunker import is_in_root_document, load_report, matched_sync_sources
from ragsql.globmatch import relative_pattern, source_matches
from ragsql.parser import parse
from ragsql.planner import (
    DEFAULT_RRF_K,
    AskPlan,
    DeletePlan,
    DropCollectionPlan,
    ExecutablePlan,
    ExplainPlan,
    IngestPlan,
    PlanError,
    SelectPlan,
    ShowCollectionsPlan,
    VectorIndexPlan,
    build_plan,
)
from ragsql.providers import (
    EmbeddingProvider,
    LLMProvider,
    MockEmbeddingProvider,
    MockLLMProvider,
    MockRerankerProvider,
    RerankerProvider,
)
from ragsql.tabular import frame_source, is_tabular_document, load_tabular

# --- Execution Results ---


@dataclass(frozen=True)
class IngestResult:
    collection: str
    files_loaded: int
    chunks_inserted: int
    embed_model: str
    documents_pruned: int = 0  # INGEST ... SYNC: deleted or ignored files
    chunks_reused: int = 0  # chunks whose stored embedding was reused, not re-embedded (#79)
    # (source, reason) of matched files that could not be read; the others were ingested (#83)
    files_skipped: tuple[tuple[str, str], ...] = ()
    files_ignored: int = 0  # matched files left out by .gitignore / the default ignore list


@dataclass(frozen=True)
class ScoreDetail:
    """Why one returned row ranked where it did (`Engine.execute(..., debug=True)`, #84).

    Component scores are None when the search does not use them (e.g. no BM25 for
    `SIMILAR TO`). `retrieval_rank`/`retrieval_score` are the first-stage (fused) rank and
    score before `RERANK`; `final_rank`/`final_score` are what the query returned.
    """

    chunk_id: str
    final_rank: int
    final_score: float
    retrieval_rank: int | None
    retrieval_score: float | None
    vector_score: float | None
    bm25_score: float | None
    exclusion_score: float | None = None
    semantic_margin: float | None = None


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    cache_hit: bool = False
    rerank_skipped: bool = False  # the optimizer's adaptive rerank skipped the reranker
    # Per-row score breakdown, in row order; only filled with execute(..., debug=True).
    score_details: tuple[ScoreDetail, ...] | None = None


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    source: str
    score: float


@dataclass(frozen=True)
class AskResult:
    question: str
    answer: str
    model: str
    citations: tuple[Citation, ...] = ()
    cache_hit: bool = False
    abstained: bool = False
    context_confidence: float | None = None
    abstain_below: float | None = None


@dataclass
class _AbstentionGate:
    threshold: float
    confidence: float | None = None

    @property
    def abstained(self) -> bool:
        return self.confidence is None or self.confidence < self.threshold


@dataclass(frozen=True)
class CollectionsResult:
    collections: tuple[CollectionInfo, ...]


@dataclass(frozen=True)
class DropResult:
    collection: str
    dropped: bool


@dataclass(frozen=True)
class ExplainStep:
    name: str
    detail: str
    duration_ms: float | None = None
    input_count: int | None = None
    output_count: int | None = None


@dataclass(frozen=True)
class DeleteResult:
    collection: str
    deleted_chunks: int


@dataclass(frozen=True)
class VectorIndexResult:
    """CREATE / DROP VECTOR INDEX; `changed` is False if it was already on (or off)."""

    collection: str
    create: bool
    changed: bool


ExecutableResult: TypeAlias = (
    IngestResult
    | QueryResult
    | AskResult
    | CollectionsResult
    | DropResult
    | DeleteResult
    | VectorIndexResult
)


@dataclass(frozen=True)
class ExplainResult:
    analyze: bool
    optimized: bool
    applied_rules: tuple[str, ...]
    backend_sql: str | None
    steps: tuple[ExplainStep, ...]
    total_ms: float | None = None
    result: ExecutableResult | None = None
    # The backend's physical path for a search and why (e.g. "single scan (rows=200 <= 500)");
    # None if the backend has no choice to make or does not report one.
    backend_path: str | None = None


ExecutionResult: TypeAlias = ExecutableResult | ExplainResult


# --- Semantic Cache ---

_DEFAULT_SEMANTIC_CACHE_THRESHOLD = 0.99
_PROTECTED_QUERY_TOKENS = re.compile(
    r"`[^`\n]+`|\b[A-Za-z_]+(?:[-.#][A-Za-z_]+)*[-.#]?\d[\w.-]*"
    r"|\b[A-Za-z][A-Za-z0-9]*_[A-Za-z_0-9]+"
    r"|[-+#]?\d+(?:[.,:/-]\d+)*(?:%|[^\W\d]\w*)?"
)


def _protected_query_tokens(query: str) -> tuple[str, ...]:
    """Keep numeric literals, digit-bearing codes, snake_case and backticked code in order."""
    return tuple(_PROTECTED_QUERY_TOKENS.findall(query))


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _CacheEntry:
    collection: str
    value: Any


class _SemanticCache:
    """In-memory LRU cache scoped by query signature.

    With an embedding, a lookup hits the most similar entry (cosine >= threshold) in
    the same scope and with identical protected tokens. With ``embedding=None`` only an
    exact scope match hits.
    """

    def __init__(
        self, threshold: float = _DEFAULT_SEMANTIC_CACHE_THRESHOLD, max_size: int = 256
    ) -> None:
        self.threshold = threshold
        self.max_size = max_size
        self._entries: OrderedDict[
            tuple[str, tuple[str, ...], tuple[float, ...] | None], _CacheEntry
        ] = OrderedDict()

    def lookup(
        self, scope_key: str, embedding: Sequence[float] | None, *, query: str = ""
    ) -> Any | None:
        tokens = _protected_query_tokens(query) if embedding is not None else ()
        if embedding is None:
            best_key: tuple[str, tuple[str, ...], tuple[float, ...] | None] | None = (
                scope_key,
                tokens,
                None,
            )
            if best_key not in self._entries:
                return None
        else:
            best_key, best_sim = None, -1.0
            for key in self._entries:
                if key[0] != scope_key or key[1] != tokens or key[2] is None:
                    continue
                sim = _cosine_similarity(key[2], embedding)
                if sim >= self.threshold and sim > best_sim:
                    best_key, best_sim = key, sim
            if best_key is None:
                return None
        self._entries.move_to_end(best_key)
        return self._entries[best_key].value

    def put(
        self,
        collection: str,
        scope_key: str,
        embedding: Sequence[float] | None,
        value: Any,
        *,
        query: str = "",
    ) -> None:
        tokens = _protected_query_tokens(query) if embedding is not None else ()
        key = (scope_key, tokens, None if embedding is None else tuple(embedding))
        self._entries[key] = _CacheEntry(collection=collection, value=value)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def invalidate_collection(self, collection: str) -> None:
        for key in [k for k, e in self._entries.items() if e.collection == collection]:
            del self._entries[key]


# --- Engine ---


class Engine:
    """End-to-end RAGSQL query execution engine.

    With the optimizer enabled, adaptive rerank is on for the built-in mock reranker
    only by default. Set adaptive_rerank=True to opt in with a real reranker.
    """

    def __init__(
        self,
        *,
        backend: StorageBackend | None = None,
        embedder: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        llm: LLMProvider | None = None,
        optimize: bool = True,
        semantic_cache_threshold: float = _DEFAULT_SEMANTIC_CACHE_THRESHOLD,
        adaptive_rerank: bool | None = None,
        base_dir: Path | None = None,
        allow_outside_root: bool = False,
    ) -> None:
        self.backend: StorageBackend = backend or DuckDBBackend()
        self.embedder: EmbeddingProvider = embedder or MockEmbeddingProvider()
        self.reranker: RerankerProvider = reranker or MockRerankerProvider()
        self.llm: LLMProvider = llm or MockLLMProvider()
        self.optimize = optimize
        self.adaptive_rerank = adaptive_rerank
        self.base_dir = base_dir
        self.allow_outside_root = allow_outside_root
        self._cache = _SemanticCache(threshold=semantic_cache_threshold)
        # (collection, model) whose stored vectors this engine's embedder reproduced (#79):
        # later INGESTs skip the probe, e.g. the folder watcher's one INGEST per file.
        self._probed: set[tuple[str, str | None]] = set()
        self._last_debug_ms: float = 0.0
        self._dataframes: dict[str, Any] = {}
        self._async_lock = RLock()
        self._async_closed = False

    def execute(
        self,
        sql: str,
        *,
        optimize: bool | None = None,
        debug: bool = False,
        abstain_below: float | None = None,
    ) -> ExecutionResult:
        """Parse, plan, optimize, and execute a RAGSQL statement.

        `debug=True` fills `QueryResult.score_details` for a `SELECT` with a search
        predicate: each row's vector, BM25 and first-stage (fused) score and its rank before
        and after `RERANK`. It runs extra component searches, so it is for inspection, not
        for production queries. Other statements ignore it.

        `abstain_below` opts an ASK with SIMILAR TO context into a minimum cosine gate.
        """
        use_opt = self.optimize if optimize is None else optimize
        self._last_debug_ms = 0.0
        stmt = parse(sql)
        if abstain_below is not None:
            inner = stmt.statement if isinstance(stmt, ExplainStatement) else stmt
            if not isinstance(inner, AskStatement):
                raise PlanError("abstain_below is only available for ASK")
            if inner.abstain_below is not None:
                raise PlanError("Specify an abstention threshold in SQL or Python, once")
            ask = replace(inner, abstain_below=abstain_below)
            stmt = replace(stmt, statement=ask) if isinstance(stmt, ExplainStatement) else ask
        adaptive_rerank = self.adaptive_rerank
        if adaptive_rerank is None:
            adaptive_rerank = isinstance(self.reranker, MockRerankerProvider)
        plan = build_plan(stmt, optimize=use_opt, adaptive_rerank=adaptive_rerank)
        if isinstance(plan, ExplainPlan):
            return self._execute_explain(plan, optimized=use_opt, debug=debug)
        if debug and isinstance(plan, SelectPlan) and plan.search is not None:
            result, hits, query_embedding = self._execute_select(
                plan, trace=None, bypass_cache=True
            )
            t_dbg = time.perf_counter()
            details = self._score_details(plan, hits, query_embedding=query_embedding)
            self._last_debug_ms = (time.perf_counter() - t_dbg) * 1000.0
            return replace(result, score_details=details)
        return self._execute_plan(plan, trace=None)

    def _score_details(
        self,
        plan: SelectPlan,
        hits: Sequence[SearchHit],
        *,
        query_embedding: tuple[float, ...] | None = None,
    ) -> tuple[ScoreDetail, ...]:
        """Explain the scores behind each final rank (#84)."""
        if plan.exclusion is not None:
            details = []
            for rank, hit in enumerate(hits, 1):
                assert hit.exclusion_scores is not None
                positive, negative = hit.exclusion_scores
                details.append(
                    ScoreDetail(
                        chunk_id=hit.chunk_id,
                        final_rank=rank,
                        final_score=hit.score,
                        retrieval_rank=hit.retrieval_rank,
                        retrieval_score=positive,
                        vector_score=positive,
                        bm25_score=None,
                        exclusion_score=negative,
                        semantic_margin=positive - negative,
                    )
                )
            return tuple(details)
        assert plan.search is not None
        bare = replace(
            plan,
            rerank=None,
            adaptive_rerank=False,
            expand_window=None,
            order_by=None,
            use_semantic_cache=False,
            projections=(),
            join_columns=(),
        )
        _, first_stage, reused_emb = self._execute_select(
            bare, trace=None, query_embedding=query_embedding
        )
        retrieval = {_hit_identity(h): (rank, h.score) for rank, h in enumerate(first_stage, 1)}

        def component(kind: str) -> dict[tuple[str | None, str], float]:
            assert plan.search is not None
            only = replace(
                bare,
                search=replace(plan.search, kind=kind, options={}),
                vector_weight=None,
                bm25_weight=None,
                hybrid_fusion=None,
                rrf_k=None,
                candidate_limit=None,  # every filtered row: BM25 statistics need them all
            )
            if plan.other_collections:
                return {
                    (subplan.collection, hit.chunk_id): hit.score
                    for subplan in _collection_plans(only)
                    for hit in self.backend.query(
                        subplan, query_embedding=reused_emb if kind == "similar" else None
                    )
                }
            _, scored, _ = self._execute_select(
                only, trace=None, query_embedding=reused_emb if kind == "similar" else None
            )
            return {_hit_identity(h): h.score for h in scored}

        kind = plan.search.kind
        vector = component("similar") if kind in ("similar", "hybrid") else {}
        bm25 = component("keyword") if kind in ("keyword", "hybrid") else {}
        details = []
        for rank, hit in enumerate(hits, 1):
            key = _hit_identity(hit)
            first = retrieval.get(key)
            details.append(
                ScoreDetail(
                    chunk_id=hit.chunk_id,
                    final_rank=rank,
                    final_score=hit.score,
                    retrieval_rank=first[0] if first else None,
                    retrieval_score=first[1] if first else None,
                    vector_score=vector.get(key),
                    bm25_score=bm25.get(key),
                )
            )
        return tuple(details)

    def clear_semantic_cache(self) -> None:
        """Forget every cached result, e.g. so a debugging run shows the full pipeline."""
        self._cache.clear()

    def close(self) -> None:
        with self._async_lock:
            if not self._async_closed:
                self.backend.close()
                self._dataframes.clear()
                self._async_closed = True

    def register_dataframe(self, name: str, frame: Any) -> None:
        """Bind a DataFrame to a name for SQL INGEST with format='dataframe'."""
        frame_source(name)
        if frame is None:
            raise ValueError("Expected a DataFrame")
        self._dataframes[name] = frame

    def unregister_dataframe(self, name: str) -> None:
        """Release an INGEST binding. Previously ingested rows stay in the collection."""
        self._dataframes.pop(name, None)

    def ingest_table(
        self,
        source: str | Path,
        collection: str,
        *,
        text_col: str,
        id_col: str | None = None,
        metadata_cols: Sequence[str] | None = None,
        chunk_options: dict[str, ScalarValue] | None = None,
        embed_model: str | None = None,
        sync: bool = False,
        respect_gitignore: bool = True,
    ) -> IngestResult:
        """Ingest CSV or Parquet files using their path or a glob."""
        plan = _tabular_ingest_plan(
            str(source),
            collection,
            text_col=text_col,
            id_col=id_col,
            metadata_cols=metadata_cols,
            chunk_options=chunk_options,
            embed_model=embed_model,
            sync=sync,
            respect_gitignore=respect_gitignore,
        )
        return self._execute_ingest(plan, trace=None)

    def ingest_dataframe(
        self,
        frame: Any,
        collection: str,
        *,
        source: str,
        text_col: str,
        id_col: str | None = None,
        metadata_cols: Sequence[str] | None = None,
        chunk_options: dict[str, ScalarValue] | None = None,
        embed_model: str | None = None,
        sync: bool = False,
    ) -> IngestResult:
        """Ingest a DataFrame with a stable source name for upserts and SYNC."""
        frame_source(source)
        if frame is None:
            raise ValueError("Expected a DataFrame")
        plan = _tabular_ingest_plan(
            source,
            collection,
            text_col=text_col,
            id_col=id_col,
            metadata_cols=metadata_cols,
            chunk_options=chunk_options,
            embed_model=embed_model,
            sync=sync,
            respect_gitignore=True,
            format_="dataframe",
        )
        return self._execute_ingest(plan, trace=None, frame=frame)

    # --- Internal Execution ---

    def _execute_plan(
        self,
        plan: ExecutablePlan,
        *,
        trace: list[ExplainStep] | None,
    ) -> ExecutableResult:
        if isinstance(plan, ShowCollectionsPlan):
            t0 = time.perf_counter()
            cols = tuple(self.backend.show_collections())
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="ShowCollections",
                        detail="List registered collections",
                        duration_ms=_elapsed_ms(t0),
                        output_count=len(cols),
                    )
                )
            return CollectionsResult(collections=cols)

        if isinstance(plan, DropCollectionPlan):
            t0 = time.perf_counter()
            dropped = self.backend.drop_collection(plan.collection)
            self._cache.invalidate_collection(plan.collection)
            self._probed = {key for key in self._probed if key[0] != plan.collection}
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="DropCollection",
                        detail=f"collection={plan.collection}",
                        duration_ms=_elapsed_ms(t0),
                    )
                )
            return DropResult(collection=plan.collection, dropped=dropped)

        if isinstance(plan, DeletePlan):
            t0 = time.perf_counter()
            deleted = self.backend.delete_chunks(plan)
            # Even 0 deletions: cached results never outlive a write to their collection.
            self._cache.invalidate_collection(plan.collection)
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="DeleteChunks",
                        detail=_delete_detail(plan),
                        duration_ms=_elapsed_ms(t0),
                        output_count=deleted,
                    )
                )
            return DeleteResult(collection=plan.collection, deleted_chunks=deleted)

        if isinstance(plan, VectorIndexPlan):
            t0 = time.perf_counter()
            set_index = getattr(self.backend, "set_vector_index", None)  # optional (#12)
            if set_index is None:
                raise PlanError(f"{type(self.backend).__name__} does not support vector indexes")
            changed = bool(set_index(plan.collection, plan.create))
            # Approximate search can return other rows than the exact one: drop cached results.
            self._cache.invalidate_collection(plan.collection)
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name=_vector_index_step(plan),
                        detail=f"collection={plan.collection}",
                        duration_ms=_elapsed_ms(t0),
                    )
                )
            return VectorIndexResult(
                collection=plan.collection, create=plan.create, changed=changed
            )

        if isinstance(plan, IngestPlan):
            return self._execute_ingest(plan, trace=trace)

        if isinstance(plan, SelectPlan):
            result, _, _ = self._execute_select(plan, trace=trace)
            return result

        if isinstance(plan, AskPlan):
            return self._execute_ask(plan, trace=trace)

        raise TypeError(f"Unsupported plan: {type(plan).__name__}")

    def _execute_ingest(
        self,
        plan: IngestPlan,
        *,
        trace: list[ExplainStep] | None,
        frame: Any = None,
    ) -> IngestResult:
        t0 = time.perf_counter()
        table_sources: frozenset[str] = frozenset()
        if plan.tabular is not None:
            if plan.tabular.format == "dataframe" and frame is None:
                frame = self._dataframes.get(plan.source)
            report, table_sources = load_tabular(
                plan,
                base_dir=self.base_dir,
                allow_outside_root=self.allow_outside_root,
                frame=frame,
            )
        else:
            report = load_report(
                plan.source,
                size=plan.chunk_size,
                overlap=plan.chunk_overlap,
                base_dir=self.base_dir,
                allow_outside_root=self.allow_outside_root,
                respect_gitignore=plan.respect_gitignore,
                strategy=plan.chunk_strategy,
                prefix=plan.chunk_prefix,
                allow_all_ignored=plan.sync,
            )
        doc_ids, text_chunks = report.doc_ids, report.chunks
        files_loaded = len(table_sources) if plan.tabular is not None else len(doc_ids)
        if trace is not None:
            left_out = ""
            if plan.chunk_strategy != "size":
                left_out += f", strategy={plan.chunk_strategy}"
            if plan.chunk_prefix != "none":
                left_out += f", prefix={plan.chunk_prefix}"
            if report.ignored:
                left_out += f", ignored={report.ignored}"
            if report.skipped:
                left_out += f", skipped={len(report.skipped)}"
            trace.append(
                ExplainStep(
                    name="LoadRowsAndChunk" if plan.tabular is not None else "LoadAndChunk",
                    detail=f"source={plan.source!r}, size={plan.chunk_size}, "
                    f"overlap={plan.chunk_overlap}{left_out}",
                    duration_ms=_elapsed_ms(t0),
                    input_count=len(doc_ids),
                    output_count=len(text_chunks),
                )
            )

        pruned: list[tuple[str, str]] = []
        if plan.sync:
            t_prune = time.perf_counter()
            pruned = self._sync_targets(plan, set(doc_ids), report.ignored_sources, table_sources)
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="Prune",
                        detail=_prune_detail(plan, pruned),
                        duration_ms=_elapsed_ms(t_prune),
                        output_count=len(pruned),
                    )
                )

        t1 = time.perf_counter()
        # Omitted EMBED USING reuses the collection's model; a different one is rejected on upsert.
        # A provider with a `record_model` (the local one) names its default on a new collection,
        # so a later change of that default is rejected too instead of mixing embeddings.
        model = (
            plan.embed_model
            or self.backend.collection_embed_model(plan.collection)
            or getattr(self.embedder, "record_model", None)
        )
        embed_model = model or "default"
        vectors, reused, embedded = self._embed_chunks(plan.collection, text_chunks, model)
        if trace is not None:
            trace.append(
                ExplainStep(
                    name="EmbedChunks",
                    detail=f"model={embed_model}, embedded={embedded}, reused={reused}",
                    duration_ms=_elapsed_ms(t1),
                    input_count=len(text_chunks),
                    output_count=len(vectors),
                )
            )

        t2 = time.perf_counter()
        records = [
            ChunkRecord(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                source=chunk.source,
                content=chunk.content,
                embedding=vec,
                metadata={**chunk.metadata, **plan.metadata},  # WITH METADATA wins
                chunk_index=chunk.index,
            )
            for chunk, vec in zip(text_chunks, vectors, strict=True)
        ]
        # A matched file that now yields no chunks still replaces its old chunks. The
        # keyword is only passed when needed, so StorageBackend implementations written
        # before it existed keep working for every other ingest.
        # SYNC prunes the same way, so pruning and the upsert share one transaction.
        emptied = sorted(set(doc_ids) - {c.doc_id for c in text_chunks})
        replaced = sorted(set(emptied) | {doc_id for doc_id, _ in pruned})
        if replaced:
            inserted = self.backend.upsert_chunks(
                plan.collection, records, embed_model=model, replace_doc_ids=replaced
            )
        else:
            inserted = self.backend.upsert_chunks(plan.collection, records, embed_model=model)
        self._cache.invalidate_collection(plan.collection)
        if trace is not None:
            trace.append(
                ExplainStep(
                    name="UpsertChunks",
                    detail=f"collection={plan.collection}",
                    duration_ms=_elapsed_ms(t2),
                    input_count=len(records),
                    output_count=inserted,
                )
            )

        return IngestResult(
            collection=plan.collection,
            files_loaded=files_loaded,
            chunks_inserted=inserted,
            embed_model=embed_model,
            documents_pruned=len(pruned),
            chunks_reused=reused,
            files_skipped=tuple(report.skipped),
            files_ignored=report.ignored,
        )

    def _embed_chunks(
        self, collection: str, chunks: Sequence[Any], model: str | None
    ) -> tuple[list[tuple[float, ...]], int, int]:
        """Embeddings for `chunks`, re-using stored ones for unchanged text (#79).

        Returns (vectors in chunk order, chunks reused, texts embedded). Stored vectors are
        only reused when `model` is the collection's model and the embedder still produces
        them: one reused text is embedded again as a probe and must match its stored vector.
        A changed embedder behind the same model name (or `default`) therefore re-embeds
        everything, and the upsert's checks see only fresh vectors, as before.
        """
        texts = [c.content for c in chunks]
        unique = list(dict.fromkeys(texts))
        stored: dict[str, tuple[float, ...]] = {}
        lookup = getattr(self.backend, "stored_embeddings", None)  # optional backend method
        if (
            lookup is not None
            and unique
            and model == self.backend.collection_embed_model(collection)
        ):
            stored = lookup(collection, unique)
        missing = [t for t in unique if t not in stored]
        probe = None
        if (collection, model) not in self._probed:
            probe = next((t for t in unique if t in stored), None)
        batch = missing + ([probe] if probe is not None else [])
        fresh = (
            dict(zip(batch, self.embedder.embed(batch, model=model), strict=True)) if batch else {}
        )
        if probe is not None and not _same_vector(fresh[probe], stored[probe]):
            rest = [t for t in unique if t not in fresh]
            if rest:
                fresh.update(zip(rest, self.embedder.embed(rest, model=model), strict=True))
            stored = {}
        elif probe is not None:
            self._probed.add((collection, model))
        vectors = {**stored, **fresh}
        reused = sum(1 for t in texts if t in stored and t not in missing)
        return [vectors[t] for t in texts], reused, len(fresh)

    def _sync_targets(
        self,
        plan: IngestPlan,
        found: set[str],
        ignored_sources: frozenset[str],
        table_sources: frozenset[str] = frozenset(),
    ) -> list[tuple[str, str]]:
        """SYNC: (doc_id, source) of stored documents under the pattern that are gone or ignored.

        Only documents ingested from inside the root qualify: outside-root ones keep just a
        file name, which cannot be matched against a root-relative pattern reliably.
        Ignored paths are used as matched, so an ignored symlink does not prune its target.
        """
        list_documents = getattr(self.backend, "list_documents", None)
        if list_documents is None:
            raise NotImplementedError(
                f"{type(self.backend).__name__} does not support INGEST ... SYNC "
                "(it has no list_documents method)"
            )
        if plan.tabular is not None and plan.tabular.format == "dataframe":
            source = frame_source(plan.source)
            return [
                (doc_id, original)
                for doc_id, original in list_documents(plan.collection)
                if original == source
                and doc_id not in found
                and is_tabular_document(doc_id, source, dataframe=True)
            ]
        root = (self.base_dir or Path.cwd()).resolve()
        pattern = relative_pattern(plan.source, root)
        if pattern is None:
            return []
        is_scoped = is_tabular_document if plan.tabular is not None else is_in_root_document
        return [
            (doc_id, source)
            for doc_id, source in list_documents(plan.collection)
            if doc_id not in found
            and source_matches(pattern, source)
            and is_scoped(doc_id, source)
            and (
                source in table_sources
                or source in ignored_sources
                or _confirmed_deleted(root, source)
            )
        ]

    def _check_collection_exists(self, collection: str) -> None:
        """Fail fast before paying for query embedding if the backend knows it is missing."""
        has_col = getattr(self.backend, "has_collection", None)
        if has_col is not None and not has_col(collection):
            raise KeyError(f"Collection '{collection}' does not exist")

    def _execute_select(
        self,
        plan: SelectPlan,
        *,
        trace: list[ExplainStep] | None,
        bypass_cache: bool = False,
        query_embedding: tuple[float, ...] | None = None,
        gate: _AbstentionGate | None = None,
    ) -> tuple[QueryResult, list[SearchHit], tuple[float, ...] | None]:
        options = dict(
            trace=trace, bypass_cache=bypass_cache, query_embedding=query_embedding, gate=gate
        )
        if plan.join is None:
            return self._select(plan, **options)
        snapshot = getattr(self.backend, "join_snapshot", None)
        if snapshot is None:
            raise PlanError("JOIN requires a backend that supports relational tables")
        with snapshot(plan):
            return self._select(plan, **options)

    def _validate_collections(self, plan: SelectPlan) -> None:
        if not plan.other_collections:
            return
        collections = (plan.collection, *plan.other_collections)
        for name in collections:
            self._check_collection_exists(name)
        if plan.search is not None and plan.search.kind in ("similar", "hybrid"):
            get_dim = getattr(self.backend, "collection_embed_dim", None)
            if get_dim is None:
                raise PlanError("Multi-collection vector search requires embedding dimensions")
            specs = {
                (self.backend.collection_embed_model(name), get_dim(name)) for name in collections
            }
            if len(specs) != 1:
                raise PlanError(
                    "Multi-collection vector search requires the same model and dimension"
                )

    def _select(
        self,
        plan: SelectPlan,
        *,
        trace: list[ExplainStep] | None,
        bypass_cache: bool,
        query_embedding: tuple[float, ...] | None,
        gate: _AbstentionGate | None = None,
    ) -> tuple[QueryResult, list[SearchHit], tuple[float, ...] | None]:
        needs_embedding = plan.search is not None and plan.search.kind in ("similar", "hybrid")
        uses_vec_cache = plan.search is not None and plan.search.kind == "similar"
        use_cache = plan.use_semantic_cache and not bypass_cache

        self._validate_collections(plan)
        if needs_embedding:
            self._check_collection_exists(plan.collection)

        def _embed_query() -> tuple[float, ...]:
            assert plan.search is not None
            t0 = time.perf_counter()
            vec = self.embedder.embed(
                [plan.search.query],
                model=self.backend.collection_embed_model(plan.collection),
            )[0]
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="EmbedQuery",
                        detail=f"kind={plan.search.kind}",
                        duration_ms=_elapsed_ms(t0),
                        input_count=1,
                        output_count=1,
                    )
                )
            return vec

        negative_embedding = None
        if plan.exclusion is not None:
            assert plan.search is not None
            t0 = time.perf_counter()
            query_embedding, negative_embedding = self.embedder.embed(
                [plan.search.query, plan.exclusion.query],
                model=self.backend.collection_embed_model(plan.collection),
            )
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="EmbedQuery",
                        detail="positive and exclusion queries in one batch",
                        duration_ms=_elapsed_ms(t0),
                        input_count=2,
                        output_count=2,
                    )
                )
        elif uses_vec_cache and query_embedding is None:
            query_embedding = _embed_query()

        scope_key = _select_cache_scope(plan)
        # Only SIMILAR TO matches by embedding similarity. KEYWORD/HYBRID scopes hold the
        # normalized query and are looked up with embedding=None before embedding the query.
        cache_embedding = query_embedding if uses_vec_cache else None
        cache_query = plan.search.query if plan.search is not None else ""
        if use_cache:
            t_cache = time.perf_counter()
            cached = self._cache.lookup(scope_key, cache_embedding, query=cache_query)
            if cached is not None:
                cached_result, cached_hits = cached
                if trace is not None:
                    trace.append(
                        ExplainStep(
                            name="SemanticCacheLookup",
                            detail="HIT (skipped retrieval & rerank)",
                            duration_ms=_elapsed_ms(t_cache),
                            output_count=len(cached_hits),
                        )
                    )
                return (
                    QueryResult(
                        columns=cached_result.columns,
                        rows=cached_result.rows,
                        cache_hit=True,
                        rerank_skipped=cached_result.rerank_skipped,
                    ),
                    list(cached_hits),
                    query_embedding,
                )
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="SemanticCacheLookup",
                        detail="MISS",
                        duration_ms=_elapsed_ms(t_cache),
                    )
                )

        if needs_embedding and query_embedding is None:
            query_embedding = _embed_query()

        hits = self._retrieve(plan, query_embedding, trace, negative_embedding=negative_embedding)
        if gate is not None:
            t_gate = time.perf_counter()
            if hits and math.isfinite(hits[0].score):
                gate.confidence = hits[0].score
            if trace is not None:
                score = f"{gate.confidence:.6f}" if gate.confidence is not None else "no score"
                decision = "abstain" if gate.abstained else "accept"
                trace.append(
                    ExplainStep(
                        name="AskAbstentionGate",
                        detail=(
                            f"top cosine={score}, threshold={gate.threshold}, decision={decision}"
                        ),
                        duration_ms=_elapsed_ms(t_gate),
                        input_count=len(hits),
                        output_count=0 if gate.abstained else len(hits),
                    )
                )
            if gate.abstained:
                return QueryResult(columns=(), rows=()), [], query_embedding
        if plan.exclusion is not None:
            hits = [replace(hit, retrieval_rank=rank) for rank, hit in enumerate(hits, 1)]

        rerank_skipped = False
        if plan.rerank is not None and plan.search is not None:
            hits, rerank_skipped = self._apply_rerank(plan, hits, trace=trace)
        if plan.expand_window is not None:
            # On the final seeds (after LIMIT and RERANK), before ORDER BY: a merged span keeps
            # its best retrieval/rerank-ranked seed. No seeds, no backend call.
            t_expand = time.perf_counter()
            seeds = len(hits)
            if hits:
                hits = self.backend.expand_window(plan.collection, hits, plan.expand_window)
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="ExpandWindow",
                        detail=f"window={plan.expand_window}",
                        duration_ms=_elapsed_ms(t_expand),
                        input_count=seeds,
                        output_count=len(hits),
                    )
                )
        if plan.order_by is not None:
            t_order = time.perf_counter()
            hits = order_hits(plan, hits)
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="OrderBy",
                        detail=_order_by_detail(plan),
                        duration_ms=_elapsed_ms(t_order),
                        input_count=len(hits),
                        output_count=len(hits),
                    )
                )

        if plan.join_columns:
            t_join = time.perf_counter()
            project_join = self.backend.project_join
            hits = project_join(plan, hits)
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="LateJoin",
                        detail=", ".join(plan.join_columns),
                        duration_ms=_elapsed_ms(t_join),
                        output_count=len(hits),
                    )
                )
        t_proj = time.perf_counter()
        columns, rows = _project_hits(plan, hits)
        if trace is not None:
            trace.append(
                ExplainStep(
                    name="Project",
                    detail=f"columns={list(columns)}",
                    duration_ms=_elapsed_ms(t_proj),
                    input_count=len(hits),
                    output_count=len(rows),
                )
            )

        result = QueryResult(
            columns=columns,
            rows=rows,
            cache_hit=False,
            rerank_skipped=rerank_skipped,
        )
        if use_cache:
            self._cache.put(
                plan.collection, scope_key, cache_embedding, (result, list(hits)), query=cache_query
            )
        return result, hits, query_embedding

    def _retrieve(
        self,
        plan: SelectPlan,
        query_embedding: tuple[float, ...] | None,
        trace: list[ExplainStep] | None,
        *,
        negative_embedding: tuple[float, ...] | None = None,
    ) -> list[SearchHit]:
        groups = []
        if trace is not None and plan.join is not None:
            trace.append(_semijoin_step(plan))
        for subplan in _collection_plans(plan):
            start = time.perf_counter()
            actual_path = None
            if subplan.exclusion is None:
                group = self.backend.query(subplan, query_embedding=query_embedding)
            else:
                assert query_embedding is not None and negative_embedding is not None
                query_excluding = getattr(self.backend, "query_excluding", None)
                if query_excluding is None:
                    raise PlanError("NOT SIMILAR TO requires a backend that supports exclusion")
                group, actual_path = query_excluding(subplan, query_embedding, negative_embedding)
            if trace is not None:
                detail = _retrieval_detail(subplan)
                if actual_path is not None:
                    detail += f", path={actual_path}"
                trace.append(
                    ExplainStep(
                        name="BackendRetrieval",
                        detail=detail,
                        duration_ms=_elapsed_ms(start),
                        output_count=len(group),
                    )
                )
            if not plan.other_collections:
                return group
            groups.append([replace(hit, collection=subplan.collection) for hit in group])

        start = time.perf_counter()
        assert plan.search is not None
        hits: dict[tuple[str, str], SearchHit] = {}
        scores: dict[tuple[str, str], float] = {}
        for group in groups:
            for rank, hit in enumerate(group, 1):
                # Chunk IDs encode a source and position, so check text as well when two
                # collections hold different revisions of a document at the same position.
                key = (hit.chunk_id, hit.content)
                if plan.search.kind == "similar":
                    if key not in hits or hit.score > hits[key].score:
                        hits[key] = hit
                        scores[key] = hit.score
                else:
                    hits.setdefault(key, hit)
                    scores[key] = scores.get(key, 0.0) + 1 / (DEFAULT_RRF_K + rank)
        order = sorted(scores, key=scores.__getitem__, reverse=True)
        if plan.per_group is not None:
            merged = [replace(hits[key], score=scores[key]) for key in order]
            merged = apply_per_group(
                merged, plan.per_group.column, plan.per_group.top_n, plan.candidate_limit
            )
        else:
            merged = [
                replace(hits[key], score=scores[key])
                for key in order[: plan.candidate_limit]
            ]
        if trace is not None:
            trace.append(
                ExplainStep(
                    name="CollectionMerge",
                    detail=_merge_detail(plan),
                    duration_ms=_elapsed_ms(start),
                    input_count=sum(map(len, groups)),
                    output_count=len(merged),
                )
            )
        return merged

    def _apply_rerank(
        self,
        plan: SelectPlan,
        hits: list[SearchHit],
        *,
        trace: list[ExplainStep] | None,
    ) -> tuple[list[SearchHit], bool]:
        assert plan.rerank is not None and plan.search is not None
        t0 = time.perf_counter()
        top_k = plan.rerank.top_k
        in_count = len(hits)

        if in_count <= 1:
            sliced = hits[:top_k]
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="Rerank",
                        detail="skipped (<= 1 candidate)",
                        duration_ms=_elapsed_ms(t0),
                        input_count=in_count,
                        output_count=len(sliced),
                    )
                )
            # Nothing to rerank, but not an *adaptive* skip: rerank_skipped is reserved for
            # the optimizer's adaptive_rerank rule (shown and counted as such).
            return sliced, False

        if plan.adaptive_rerank and plan.adaptive_rerank_margin is not None:
            # hits arrive sorted by retrieval score (ORDER BY runs after rerank). The gap is
            # relative to the top score so BM25, cosine and hybrid scales behave the same.
            s0, s1 = hits[0].score, hits[1].score
            gap = (s0 - s1) / max(abs(s0), 1e-9)
            if s0 > 0 and gap >= plan.adaptive_rerank_margin:
                sliced = hits[:top_k]
                if trace is not None:
                    trace.append(
                        ExplainStep(
                            name="AdaptiveRerank",
                            detail=f"skipped (top-1 relative gap {gap:.3f} >= "
                            f"{plan.adaptive_rerank_margin:.2f})",
                            duration_ms=_elapsed_ms(t0),
                            input_count=in_count,
                            output_count=len(sliced),
                        )
                    )
                return sliced, True

        ranked = self.reranker.rerank(
            plan.search.query,
            [h.content for h in hits],
            top_k=top_k,
            model=plan.rerank.model,
        )
        reranked_hits = [replace(hits[idx], score=score) for idx, score in ranked]
        if trace is not None:
            model_name = plan.rerank.model or "default"
            trace.append(
                ExplainStep(
                    name="Rerank",
                    detail=f"model={model_name}, top_k={top_k}",
                    duration_ms=_elapsed_ms(t0),
                    input_count=in_count,
                    output_count=len(reranked_hits),
                )
            )
        return reranked_hits, False

    def _execute_ask(
        self,
        plan: AskPlan,
        *,
        trace: list[ExplainStep] | None,
    ) -> AskResult:
        model_name = plan.model or "default"
        ask_embedding: tuple[float, ...] | None = None
        ask_scope = _ask_cache_scope(plan)

        if plan.use_semantic_cache:
            self._check_collection_exists(plan.context.collection)
            t_emb = time.perf_counter()
            ask_embedding = self.embedder.embed(
                [plan.question],
                model=self.backend.collection_embed_model(plan.context.collection),
            )[0]
            cached: AskResult | None = self._cache.lookup(
                ask_scope, ask_embedding, query=plan.question
            )
            if cached is not None:
                if trace is not None:
                    trace.append(
                        ExplainStep(
                            name="AskSemanticCacheLookup",
                            detail="HIT (skipped context retrieval & LLM)",
                            duration_ms=_elapsed_ms(t_emb),
                        )
                    )
                return AskResult(
                    question=plan.question,
                    answer=cached.answer,
                    model=cached.model,
                    citations=cached.citations,
                    cache_hit=True,
                )
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="AskSemanticCacheLookup",
                        detail="MISS",
                        duration_ms=_elapsed_ms(t_emb),
                    )
                )

        reuse_emb = (
            ask_embedding
            if ask_embedding is not None
            and plan.context.search is not None
            and plan.context.search.kind in ("similar", "hybrid")
            and plan.context.search.query == plan.question
            else None
        )
        gate = _AbstentionGate(plan.abstain_below) if plan.abstain_below is not None else None
        _, context_hits, _ = self._execute_select(
            plan.context, trace=trace, query_embedding=reuse_emb, gate=gate
        )

        if gate is not None and gate.abstained:
            return AskResult(
                question=plan.question,
                answer="Insufficient retrieved context to answer.",
                model=model_name,
                abstained=True,
                context_confidence=gate.confidence,
                abstain_below=gate.threshold,
            )

        t_llm = time.perf_counter()
        answer = self.llm.generate(
            plan.question,
            [h.content for h in context_hits],
            model=plan.model,
        )
        if trace is not None:
            trace.append(
                ExplainStep(
                    name="LLMGenerate",
                    detail=f"model={model_name}, citations={plan.with_citations}",
                    duration_ms=_elapsed_ms(t_llm),
                    input_count=len(context_hits),
                    output_count=1,
                )
            )

        citations = (
            tuple(
                Citation(chunk_id=h.chunk_id, source=h.source, score=h.score) for h in context_hits
            )
            if plan.with_citations
            else ()
        )
        result = AskResult(
            question=plan.question,
            answer=answer,
            model=model_name,
            citations=citations,
            cache_hit=False,
            context_confidence=gate.confidence if gate is not None else None,
            abstain_below=plan.abstain_below,
        )
        if plan.use_semantic_cache and ask_embedding is not None:
            self._cache.put(
                plan.context.collection, ask_scope, ask_embedding, result, query=plan.question
            )
        return result

    def _execute_explain(
        self, plan: ExplainPlan, *, optimized: bool, debug: bool = False
    ) -> ExplainResult:
        inner = plan.plan
        applied_rules: tuple[str, ...] = ()
        backend_sql: str | None = None

        backend_path: str | None = None
        if isinstance(inner, (SelectPlan, AskPlan)):
            applied_rules = inner.applied_rules
            select = inner.context if isinstance(inner, AskPlan) else inner
            self._validate_collections(select)
            if select.join is not None:
                snapshot = getattr(self.backend, "join_snapshot", None)
                if snapshot is None:
                    raise PlanError("JOIN requires a backend that supports relational tables")
                with snapshot(select):
                    backend_sql, backend_path = self._explain_select(select)
            else:
                backend_sql, backend_path = self._explain_select(select)
        elif isinstance(inner, DeletePlan):
            backend_sql = self.backend.explain_delete_sql(inner)

        if not plan.analyze:
            planned_steps = _describe_planned_steps(inner)
            if isinstance(inner, IngestPlan) and inner.sync and inner.tabular is None:
                # Preview what SYNC would prune: globbing only, nothing is read or written.
                found, ignored = matched_sync_sources(
                    inner.source,
                    base_dir=self.base_dir,
                    allow_outside_root=self.allow_outside_root,
                    respect_gitignore=inner.respect_gitignore,
                )
                pruned = self._sync_targets(inner, found, ignored)
                planned_steps = [
                    ExplainStep(
                        name="Prune",
                        detail=_prune_detail(inner, pruned),
                        output_count=len(pruned),
                    )
                    if step.name == "Prune"
                    else step
                    for step in planned_steps
                ]
            return ExplainResult(
                analyze=False,
                optimized=optimized,
                applied_rules=applied_rules,
                backend_sql=backend_sql,
                backend_path=backend_path,
                steps=tuple(planned_steps),
            )

        trace: list[ExplainStep] = []
        t_start = time.perf_counter()
        if debug and isinstance(inner, SelectPlan) and inner.search is not None:
            result, hits, query_embedding = self._execute_select(
                inner, trace=trace, bypass_cache=True
            )
            total_ms = _elapsed_ms(t_start)
            t_dbg = time.perf_counter()
            details = self._score_details(inner, hits, query_embedding=query_embedding)
            self._last_debug_ms = (time.perf_counter() - t_dbg) * 1000.0
            exec_result: ExecutableResult = replace(result, score_details=details)
        else:
            exec_result = self._execute_plan(inner, trace=trace)
            total_ms = _elapsed_ms(t_start)
        return ExplainResult(
            analyze=True,
            optimized=optimized,
            applied_rules=applied_rules,
            backend_sql=backend_sql,
            backend_path=backend_path,
            steps=tuple(trace),
            total_ms=total_ms,
            result=exec_result,
        )

    def _explain_select(self, plan: SelectPlan) -> tuple[str, str | None]:
        explain_path = getattr(self.backend, "explain_path", None)  # optional (#59)
        plans = _collection_plans(plan)
        if not plan.other_collections:
            return (
                self.backend.explain_sql(plan),
                explain_path(plan) if explain_path is not None else None,
            )
        sql = "\n".join(
            f"-- {part.collection}\n{self.backend.explain_sql(part)};" for part in plans
        )
        paths = (
            "; ".join(f"{p.collection}: {explain_path(p) or 'scan'}" for p in plans)
            if explain_path is not None
            else None
        )
        return sql, paths


# --- Helpers ---


def _tabular_ingest_plan(
    source: str,
    collection: str,
    *,
    text_col: str,
    id_col: str | None,
    metadata_cols: Sequence[str] | None,
    chunk_options: dict[str, ScalarValue] | None,
    embed_model: str | None,
    sync: bool,
    respect_gitignore: bool,
    format_: str | None = None,
) -> IngestPlan:
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", collection):
        raise PlanError(f"Invalid collection name {collection!r}")
    options: dict[str, ScalarValue] = {"text_col": text_col, "respect_gitignore": respect_gitignore}
    if id_col is not None:
        options["id_col"] = id_col
    if format_ is not None:
        options["format"] = format_
    plan = build_plan(
        IngestStatement(
            source=source,
            collection=collection,
            chunk_options=chunk_options or {},
            embed_model=embed_model,
            sync=sync,
            options=options,
        )
    )
    assert isinstance(plan, IngestPlan) and plan.tabular is not None
    if metadata_cols is None:
        return plan
    if isinstance(metadata_cols, str) or any(
        not isinstance(col, str) or not col.strip() for col in metadata_cols
    ):
        raise PlanError("metadata_cols must be a sequence of column names")
    cols = tuple(metadata_cols)
    if len(set(cols)) != len(cols):
        raise PlanError("metadata_cols must name distinct columns")
    return replace(plan, tabular=replace(plan.tabular, metadata_cols=cols))


def _hit_identity(hit: SearchHit) -> tuple[str | None, str]:
    return hit.collection, hit.chunk_id


def _collection_plans(plan: SelectPlan) -> tuple[SelectPlan, ...]:
    if not plan.other_collections:
        return (plan,)
    assert plan.search is not None
    depth = None if plan.per_group is not None else plan.candidate_limit
    if depth is not None and plan.search.kind != "similar":
        depth = max(4 * depth, 20)
    return tuple(
        replace(
            plan,
            collection=name,
            other_collections=(),
            candidate_limit=depth,
            order_by=None,
            per_group=None,
        )
        for name in (plan.collection, *plan.other_collections)
    )


def _merge_detail(plan: SelectPlan) -> str:
    assert plan.search is not None
    fusion = "raw cosine" if plan.search.kind == "similar" else f"RRF (k={DEFAULT_RRF_K})"
    depth = _collection_plans(plan)[0].candidate_limit
    return (
        f"{fusion}, collections={1 + len(plan.other_collections)}, "
        f"per-collection depth={depth}, limit={plan.candidate_limit}"
    )


def _retrieval_detail(plan: SelectPlan) -> str:
    detail = (
        f"collection={plan.collection}, search={_search_label(plan)}, "
        f"filter_mode={plan.filter_mode or 'none'}, limit={plan.candidate_limit}"
    )
    if plan.exclusion is not None:
        detail += f", semantic exclusion margin > {plan.exclusion.delta}"
    if plan.per_group is not None:
        detail += f", per_group={plan.per_group.column} top {plan.per_group.top_n}"
    return detail


def _semijoin_step(plan: SelectPlan) -> ExplainStep:
    assert plan.join is not None
    return ExplainStep(
        name="PreSearchSemiJoin",
        detail=(
            f"{plan.collection}.{plan.join.column} = {plan.join.table}.{plan.join.key} "
            "(applied inside retrieval before scoring)"
        ),
    )


def _same_vector(a: Sequence[float], b: Sequence[float], tol: float = 1e-4) -> bool:
    """True when two embeddings agree: same dimension, cosine within `tol` of 1."""
    if len(a) != len(b):
        return False
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return na == nb
    return dot / (na * nb) >= 1.0 - tol


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


def _normalize_query(query: str) -> str:
    # Case and whitespace never change BM25 tokens (the tokenizer lowercases).
    return " ".join(query.lower().split())


def _order_by_detail(plan: SelectPlan) -> str:
    assert plan.order_by is not None
    expr = plan.order_by.expr
    name = "SCORE()" if isinstance(expr, ScoreExpr) else expr.name
    return f"{name} {plan.order_by.direction}"


def _vector_index_step(plan: VectorIndexPlan) -> str:
    return "CreateVectorIndex" if plan.create else "DropVectorIndex"


def _delete_detail(plan: DeletePlan) -> str:
    scope = "all chunks" if plan.metadata_filter is None else "metadata filter"
    return f"collection={plan.collection}, where={scope}"


def _search_label(plan: SelectPlan) -> str:
    """Search kind for EXPLAIN; RRF fusion is spelled out, the default output is unchanged."""
    if plan.search is None:
        return "scan"
    if plan.hybrid_fusion == "rrf":
        return f"hybrid(fusion=rrf, rrf_k={plan.rrf_k})"
    return plan.search.kind


def _select_cache_scope(plan: SelectPlan) -> str:
    search = plan.search
    return repr(
        (
            "select",
            plan.collection,
            plan.metadata_filter,
            search.kind if search else None,
            # '2025' vs '2026' are near-equal vectors but disjoint BM25 terms, so anything
            # BM25-scored (KEYWORD, HYBRID) is cached by exact normalized query.
            _normalize_query(search.query) if search and search.kind != "similar" else None,
            plan.vector_weight,
            plan.bm25_weight,
            plan.hybrid_fusion,
            plan.rrf_k,
            plan.candidate_limit,
            plan.rerank,
            plan.adaptive_rerank,
            plan.order_by,
            plan.projections,
            plan.expand_window,
            plan.per_group,
        )
    )


def _ask_cache_scope(plan: AskPlan) -> str:
    search = plan.context.search
    return repr(
        (
            "ask",
            _select_cache_scope(plan.context),
            search.query if search and search.kind == "similar" else None,
            plan.model,
            plan.with_citations,
        )
    )


def _project_hits(
    plan: SelectPlan,
    hits: Sequence[SearchHit],
) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...]]:
    if len(plan.projections) == 1 and plan.projections[0].expr == "*":
        cols = ("chunk_id", "doc_id", "source", "content", "score", "metadata")
        rows = tuple(
            {
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
                "source": h.source,
                "content": h.content,
                "score": h.score,
                "metadata": dict(h.metadata),
            }
            for h in hits
        )
        return cols, rows

    col_names: list[str] = []
    for proj in plan.projections:
        if isinstance(proj.expr, ScoreExpr):
            col_names.append(proj.alias or "score")
        elif isinstance(proj.expr, ColumnExpr):
            col_names.append(proj.alias or proj.expr.name.split(".")[-1])
        else:
            col_names.append("*")

    rows_list: list[dict[str, Any]] = []
    for h in hits:
        row: dict[str, Any] = {}
        for name, proj in zip(col_names, plan.projections, strict=True):
            if isinstance(proj.expr, ScoreExpr):
                row[name] = h.score
            elif isinstance(proj.expr, ColumnExpr):
                col = proj.expr.name
                if col == "chunk_id":
                    row[name] = h.chunk_id
                elif col == "doc_id":
                    row[name] = h.doc_id
                elif col == "source":
                    row[name] = h.source
                elif col == "content":
                    row[name] = h.content
                elif col == "metadata":
                    row[name] = dict(h.metadata)
                elif "." in col:
                    row[name] = h.joined[col]
                else:
                    row[name] = h.metadata.get(col)
        rows_list.append(row)
    return tuple(col_names), tuple(rows_list)


def _confirmed_deleted(root: Path, source: str) -> bool:
    """Whether the file behind a stored source is really gone, so SYNC may prune it.

    glob silently skips what it cannot read (e.g. a directory without permission), so not
    being matched does not prove deletion. Only a missing path counts. A file that exists
    under another case only (a rename on a case-insensitive file system) counts as gone,
    since it is re-ingested under its new name; anything unreadable is kept.
    """
    path = root / source
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    try:
        return path.name not in os.listdir(path.parent)
    except OSError:
        return False


def _prune_detail(plan: IngestPlan, pruned: Sequence[tuple[str, str]], shown: int = 10) -> str:
    """Prune step detail: the collection, the pattern and the sources SYNC removes."""
    sources = [source for _, source in pruned]
    detail = f"collection={plan.collection}, pattern={plan.source!r}, documents={len(sources)}"
    if sources:
        detail += ": " + ", ".join(sources[:shown])
        if len(sources) > shown:
            detail += f", ... (+{len(sources) - shown} more)"
    return detail


def _describe_planned_steps(plan: ExecutablePlan) -> list[ExplainStep]:
    if isinstance(plan, ShowCollectionsPlan):
        return [ExplainStep(name="ShowCollections", detail="List registered collections")]
    if isinstance(plan, DropCollectionPlan):
        return [ExplainStep(name="DropCollection", detail=f"collection={plan.collection}")]
    if isinstance(plan, DeletePlan):
        return [ExplainStep(name="DeleteChunks", detail=_delete_detail(plan))]
    if isinstance(plan, VectorIndexPlan):
        return [ExplainStep(name=_vector_index_step(plan), detail=f"collection={plan.collection}")]
    if isinstance(plan, IngestPlan):
        return [
            ExplainStep(
                name="LoadRowsAndChunk" if plan.tabular is not None else "LoadAndChunk",
                detail=f"source={plan.source!r}, size={plan.chunk_size}, "
                f"overlap={plan.chunk_overlap}",
            ),
            *(
                [
                    ExplainStep(
                        name="Prune",
                        detail="Synchronize rows within the tabular source" if plan.tabular else "",
                    )
                ]
                if plan.sync
                else []
            ),
            ExplainStep(name="EmbedChunks", detail=f"model={plan.embed_model or 'default'}"),
            ExplainStep(name="UpsertChunks", detail=f"collection={plan.collection}"),
        ]
    if isinstance(plan, SelectPlan):
        steps: list[ExplainStep] = []
        needs_embedding = plan.search is not None and plan.search.kind in ("similar", "hybrid")
        uses_vec_cache = plan.search is not None and plan.search.kind == "similar"
        if plan.exclusion is not None:
            steps.append(
                ExplainStep(name="EmbedQuery", detail="positive and exclusion queries in one batch")
            )
        elif uses_vec_cache:
            steps.append(ExplainStep(name="EmbedQuery", detail=f"kind={plan.search.kind}"))
        if plan.use_semantic_cache:
            detail = (
                "cosine >= threshold and protected tokens match"
                if uses_vec_cache
                else "exact query match"
            )
            steps.append(ExplainStep(name="SemanticCacheLookup", detail=detail))
        if needs_embedding and not uses_vec_cache:
            assert plan.search is not None
            steps.append(ExplainStep(name="EmbedQuery", detail=f"kind={plan.search.kind}"))
        if plan.join is not None:
            steps.append(_semijoin_step(plan))
        steps.extend(
            ExplainStep(
                name="BackendRetrieval",
                detail=_retrieval_detail(part),
            )
            for part in _collection_plans(plan)
        )
        if plan.other_collections:
            steps.append(ExplainStep(name="CollectionMerge", detail=_merge_detail(plan)))
        if plan.rerank is not None:
            name = "AdaptiveRerank" if plan.adaptive_rerank else "Rerank"
            steps.append(
                ExplainStep(
                    name=name,
                    detail=f"model={plan.rerank.model or 'default'}, top_k={plan.rerank.top_k}",
                )
            )
        if plan.expand_window is not None:
            steps.append(ExplainStep(name="ExpandWindow", detail=f"window={plan.expand_window}"))
        if plan.order_by is not None:
            steps.append(ExplainStep(name="OrderBy", detail=_order_by_detail(plan)))
        if plan.join_columns:
            steps.append(ExplainStep(name="LateJoin", detail=", ".join(plan.join_columns)))
        steps.append(ExplainStep(name="Project", detail="Format output columns"))
        return steps
    if isinstance(plan, AskPlan):
        steps = []
        if plan.use_semantic_cache:
            steps.append(
                ExplainStep(
                    name="AskSemanticCacheLookup",
                    detail="cosine >= threshold and protected tokens match",
                )
            )
        context_steps = _describe_planned_steps(plan.context)
        if plan.abstain_below is not None:
            last_retrieval = max(
                i
                for i, step in enumerate(context_steps)
                if step.name in ("BackendRetrieval", "CollectionMerge")
            )
            context_steps.insert(
                last_retrieval + 1,
                ExplainStep(
                    name="AskAbstentionGate",
                    detail=f"top pre-rerank cosine must be >= {plan.abstain_below}",
                ),
            )
        steps.extend(context_steps)
        steps.append(
            ExplainStep(
                name="LLMGenerate",
                detail=(
                    f"model={plan.model or 'default'}, citations={plan.with_citations}"
                    + (", after passing gate" if plan.abstain_below is not None else "")
                ),
            )
        )
        return steps
    return []
