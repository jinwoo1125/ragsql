"""DuckDB storage backend supporting metadata filtering, vector, BM25, and hybrid search."""

from __future__ import annotations

import functools
import heapq
import json
import math
import operator
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import duckdb

from ragsql.ast import (
    BoolExpr,
    ComparisonPredicate,
    InPredicate,
    LikePredicate,
    NotExpr,
    NullPredicate,
    Predicate,
    SemiJoinPredicate,
)
from ragsql.backends.base import (
    ChunkRecord,
    CollectionInfo,
    SearchHit,
    apply_per_group,
    hit_field,
    merge_windows,
    order_hits,
)
from ragsql.planner import DeletePlan, PlanError, SelectPlan

_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")
_HANGUL_RE = re.compile(r"[가-힣]")
_BUILTIN_COLUMNS = frozenset({"chunk_id", "doc_id", "source", "content"})
_REGISTRY_TABLE = "_ragsql_collections"
# Bump when _tokenize changes: collections indexed with another version fall back to
# Python BM25 until their next upsert rebuilds the postings.
_BM25_INDEX_VERSION = 1
# With this few candidates, re-tokenizing them is cheaper than a postings lookup (whose
# cost follows how common the query terms are in the whole collection).
_BM25_POSTINGS_MIN_CANDIDATES = 200
_POSTINGS_DDL = (
    'CREATE TABLE IF NOT EXISTS "{table}" (chunk_id VARCHAR NOT NULL, doc_id VARCHAR NOT NULL, '
    "term VARCHAR NOT NULL, tf INTEGER NOT NULL)"
)
# Columns of a full row, in the order _row_to_hit expects.
_FULL_COLUMNS = "chunk_id, doc_id, source, content, metadata"
# The shadow table (#12) copies every column a prefilter may read except `content` (#61).
_SHADOW_COLUMNS = "chunk_id, doc_id, source, metadata"
# Typed filter columns (#70): metadata key -> (shadow column, type class). A promoted key's
# column holds the value only where the row's JSON type is of that class, else NULL.
TypedKeys = Mapping[str, tuple[str, str]]
# Rows read to choose which metadata keys get a typed column.
_TYPED_KEYS_SAMPLE_ROWS = 2000
# CREATE VECTOR INDEX (#12): an in-memory database holds one shadow table per indexed
# collection, (chunk_id, doc_id, FLOAT[dim] embedding) with an HNSW index on it. It is never
# written to the .duckdb file (DuckDB's HNSW persistence is experimental), so it is rebuilt
# from the collection table on first use after the file is opened.
_VEC_DB = "ragsql_vec"
# A filtered HNSW search estimates its filter's selectivity on a fixed random sample of
# this many shadow rows (#66), rebuilt after every write.
_SELECTIVITY_SAMPLE_ROWS = 2000
# Over-fetch asks the unfiltered index for this many times the candidates the estimated
# selectivity predicts it needs (#66).
_OVERFETCH_FACTOR = 2
# The HNSW rescore looks its candidates up by chunk_id (#98). DuckDB pushes the ids of
# `chunk_id IN (SELECT unnest(?))` into the table scan only up to `dynamic_or_filter_threshold`
# (50) ids; above that it reads every row's embedding before the join discards them (50k x
# 768: about 6 ms in memory, 24 ms from a file, against under 1 ms). `list_contains` keeps
# the ids filtering the scan at any count, but costs a little per id: past this many ids
# (measured crossover 1,500-3,000) reading every row is cheaper again.
_RESCORE_LIST_LOOKUP_MAX = 1000


@dataclass(frozen=True)
class CostConfig:
    """Constants for the backend's size-aware choice of physical path (#59).

    `single_scan_max_rows`: a search with a LIMIT on a collection of at most this many rows
    runs one full scan instead of the pushed-down top-k (`SIMILAR TO`) or the two-stage late
    materialization (`KEYWORD` / `HYBRID`). Both paths return the same rows; below about
    500-800 rows the single scan is faster because the two-stage paths pay a fixed cost for
    the extra sort or statement (measured with mock providers in #59). The count is the whole
    collection's, even with a metadata filter, so a filter can only make this conservative.
    0 always takes the two-stage paths, as before #59.

    `hnsw_ef_search`: how many candidates an HNSW search (CREATE VECTOR INDEX, #12) keeps
    while walking the graph. DuckDB's default is 64; 256 lifted recall@10 on hard random
    vectors from 0.70 to 0.96 for about 10% more time, so it is the default here.

    A filtered `SIMILAR TO` on an indexed collection takes one of three paths (#66),
    chosen per query from the filter's selectivity, which is estimated on a sample:

    - At or above `hnsw_overfetch_min_selectivity`, over-fetch. An unfiltered index search
      returns about 2k / selectivity candidates, capped at `hnsw_overfetch_max_candidates`.
      The filter is applied while they are rescored.
    - At or above `hnsw_filtered_min_selectivity`, filtered HNSW if the filter reads at
      most one shadow column. The filter is evaluated inside the index search (#61, #104).
    - Otherwise, exact search.

    Both thresholds default to 7.5% (#69). On 50k real embeddings, the exact scan won
    across random, near and far filters through 5%. Over-fetch was faster at 10% and 20%
    for random and near filters. Set the filtered threshold below the over-fetch threshold
    to give filtered HNSW an initial range. A threshold above 1 disables initial routing to
    that path.

    `hnsw_overfetch_fallback`: what an over-fetch that comes up short (fewer than k
    candidates pass the filter) reruns. "exact" (the default) runs the exact scan. On
    50k real embeddings with a 10% far filter, this lowered P95 from 18.5 to 7.1 ms
    (#69). "filtered" tries filtered HNSW (#68) when the filter can use the index, then
    runs the exact scan if the result is still short. Multi-column filters rerun exactly.

    `hnsw_float_exact_scan`: on an indexed collection, a filtered search that runs exactly
    (below `hnsw_filtered_min_selectivity`, or the rerun of a short index search) finds its
    candidates with FLOAT cosine on the in-memory index table, then rescores them in DOUBLE
    on the main table (#72). Every row within FLOAT's error of the k-th score is rescored,
    so the rows, scores and tie order are those of the DOUBLE exact search. On 50k real
    embeddings it took 13-15 ms against 17-23 ms. False keeps the DOUBLE scan.

    `hnsw_typed_filter_keys`: how many metadata keys the in-memory index table copies into
    typed columns (#70), chosen when it is built: the keys found in most of a 2,000-row
    sample, each typed as its most common JSON type (number, string or bool). Filters on
    the index table compare those columns instead of parsing JSON, with the same results:
    a row whose value is missing, null or of another type holds NULL and fails, as before.
    On 50k rows a 1% filter went from 18.9 to 0.8 ms on the exact path, and filtered HNSW
    and over-fetch got 53-67% faster. Each key costs about 8 bytes per row. 0 turns it off.
    """

    single_scan_max_rows: int = 500
    hnsw_ef_search: int = 256
    hnsw_overfetch_min_selectivity: float = 0.075
    hnsw_filtered_min_selectivity: float = 0.075
    hnsw_overfetch_max_candidates: int = 2000
    hnsw_overfetch_fallback: str = "exact"
    hnsw_float_exact_scan: bool = True
    hnsw_typed_filter_keys: int = 16

    def __post_init__(self) -> None:
        if type(self.single_scan_max_rows) is not int or self.single_scan_max_rows < 0:
            got = self.single_scan_max_rows
            raise ValueError(f"single_scan_max_rows must be a non-negative int, got {got!r}")
        if type(self.hnsw_ef_search) is not int or self.hnsw_ef_search < 1:
            got = self.hnsw_ef_search
            raise ValueError(f"hnsw_ef_search must be a positive int, got {got!r}")
        for name in ("hnsw_overfetch_min_selectivity", "hnsw_filtered_min_selectivity"):
            got = getattr(self, name)
            if type(got) not in (int, float) or not 0 <= got < float("inf"):
                raise ValueError(f"{name} must be a non-negative number, got {got!r}")
        got = self.hnsw_overfetch_max_candidates
        if type(got) is not int or got < 1:
            raise ValueError(f"hnsw_overfetch_max_candidates must be a positive int, got {got!r}")
        if type(self.hnsw_typed_filter_keys) is not int or self.hnsw_typed_filter_keys < 0:
            got = self.hnsw_typed_filter_keys
            raise ValueError(f"hnsw_typed_filter_keys must be a non-negative int, got {got!r}")
        if type(self.hnsw_float_exact_scan) is not bool:
            got = self.hnsw_float_exact_scan
            raise ValueError(f"hnsw_float_exact_scan must be a bool, got {got!r}")
        if self.hnsw_overfetch_fallback not in ("filtered", "exact"):
            got = self.hnsw_overfetch_fallback
            raise ValueError(f"hnsw_overfetch_fallback must be 'filtered' or 'exact', got {got!r}")


_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "=": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
# Python type class -> DuckDB json_type() values it may match. Comparisons across
# classes (e.g. '2026' vs 2026) are FALSE in both prefilter (SQL) and postfilter (Python).
_JSON_TYPES = {
    "bool": "('BOOLEAN')",
    "num": "('BIGINT', 'UBIGINT', 'DOUBLE')",
    "str": "('VARCHAR')",
}


def _validate_ident(name: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid identifier: {name!r}")
    return name


def _table_name(collection: str) -> str:
    return f"col_{_validate_ident(collection)}"


def _postings_table(collection: str) -> str:
    # A prefix no collection table can have: `col_*` never starts with `bm25_`.
    return f"bm25_{_validate_ident(collection)}"


def _vec_table(collection: str) -> str:
    return f'{_VEC_DB}."vec_{_validate_ident(collection)}"'


def _vec_sample_table(collection: str) -> str:
    return f'{_VEC_DB}."vsample_{_validate_ident(collection)}"'


def _filter_columns(pred: Predicate) -> set[str]:
    """Every column a metadata filter reads (built-in columns or metadata keys)."""
    if isinstance(pred, BoolExpr):
        return set().union(*(_filter_columns(p) for p in pred.operands))
    if isinstance(pred, NotExpr):
        return _filter_columns(pred.operand)
    return {pred.column}


def _uses_hnsw(plan: SelectPlan) -> bool:
    """SIMILAR TO with a LIMIT: the shape HNSW can answer, with or without a prefilter (#61).

    The shadow table copies `doc_id`, `source` and `metadata`, so a prefilter compiles against
    it unchanged. Two filters keep the exact path: one that reads `content` (the text is not
    copied) and a postfilter, which must see every row before the limit.
    """
    # A relational filter must run before scoring, and cannot be applied inside VSS.
    if plan.join is not None or plan.per_group is not None:
        return False
    if plan.search is None or plan.search.kind != "similar" or plan.candidate_limit is None:
        return False
    pred = plan.metadata_filter
    if pred is None:
        return True
    return plan.filter_mode != "postfilter" and "content" not in _filter_columns(pred)


def _typed_column_sql(key: str, kind: str) -> str:
    """The shadow expression for a typed filter column (#70): the value where the key's JSON
    type is of `kind`, else NULL, so a typed comparison has the JSON predicate's truth."""
    path = _json_path(_validate_ident(key))
    type_ok = f"json_type(metadata, '{path}') IN {_JSON_TYPES[kind]}"
    if kind == "str":
        value = f"json_extract_string(metadata, '{path}')"
    else:
        sql_type = "BOOLEAN" if kind == "bool" else "DOUBLE"
        value = f"TRY_CAST(json_extract(metadata, '{path}') AS {sql_type})"
    return f"CASE WHEN {type_ok} THEN {value} END"


def _physical_filter_columns(pred: Predicate, typed: TypedKeys | None) -> set[str]:
    """The table columns `_compile_predicate(pred, typed)` reads."""
    if isinstance(pred, BoolExpr):
        return set().union(*(_physical_filter_columns(op, typed) for op in pred.operands))
    if isinstance(pred, NotExpr):
        return _physical_filter_columns(pred.operand, typed)
    if isinstance(pred, InPredicate):
        return _physical_filter_columns(_in_as_or(pred), typed) if pred.values else set()
    column = getattr(pred, "column", "")
    if column in _BUILTIN_COLUMNS:
        if isinstance(pred, NullPredicate) or (
            isinstance(pred, ComparisonPredicate) and _type_class(pred.value) != "str"
        ):
            return set()  # These predicates on NOT NULL VARCHAR columns compile to constants.
        return {column}
    if typed and column in typed:
        kind = typed[column][1]
        if isinstance(pred, LikePredicate) and kind == "str":
            return {typed[column][0]}
        if isinstance(pred, ComparisonPredicate) and _type_class(pred.value) == kind:
            return {typed[column][0]}
    return {"metadata"}


def _ann_sql(
    plan: SelectPlan, dim: int, *, with_filter: bool = True, typed: TypedKeys | None = None
) -> tuple[str, list[Any]]:
    """Stage 1 of an HNSW search: the approximate top-N chunk_ids.

    Returns the SQL and the filter's params; the caller binds the query embedding and then
    the limit after them. `with_filter=False` leaves the filter out (over-fetch, #66).
    Selecting only chunk_id (not the distance) keeps the statement in the shape DuckDB's
    HNSW optimizer rewrites into an index scan. The filter is wrapped in
    CASE: DuckDB 2.0 pushes a bare conjunction (e.g. the `json_type(..) AND value = ?` of
    a comparison) into the table scan, and the index scan is then not chosen at all.
    """
    where_sql = ""
    params: list[Any] = []
    if with_filter and plan.metadata_filter is not None:
        clause, params = _compile_predicate(plan.metadata_filter, typed)
        where_sql = f" WHERE CASE WHEN {clause} THEN TRUE ELSE FALSE END"
    sql = (
        f"SELECT chunk_id FROM {_vec_table(plan.collection)}{where_sql} "
        f"ORDER BY array_cosine_distance(e, CAST(? AS FLOAT[{dim}])) LIMIT ?"
    )
    return sql, params


def _float_scan_margin(dim: int) -> float:
    """How far below the k-th FLOAT cosine an exact-top-k row's FLOAT cosine can lie (#72).

    A FLOAT dot product of unit-scale vectors is off by at most about dim * 2^-24, and the
    two norms and the casts add as much again; 16x that covers it with room to spare
    (7.3e-4 at 768 dims, against about 1e-7 actually seen on real embeddings).
    """
    return 16 * dim * 2.0**-24


def _float_exact_sql(
    plan: SelectPlan, dim: int, *, typed: TypedKeys | None = None
) -> tuple[str, list[Any]]:
    """Candidates for an exact filtered top k, found with FLOAT cosine on the shadow (#72).

    Every row whose FLOAT score is within the error margin of the k-th FLOAT score is kept
    (and every row whose FLOAT score is NaN), so the DOUBLE rescore sees every row that can
    be in the exact top k, ties included. The filter is a bare conjunction, which DuckDB
    pushes into the scan instead of using the HNSW index. Params: embedding, the filter's
    params, k, margin.
    """
    assert plan.metadata_filter is not None
    clause, params = _compile_predicate(plan.metadata_filter, typed)
    sql = (
        "WITH c AS (SELECT chunk_id, _f, COALESCE(CASE WHEN isnan(_f) THEN NULL ELSE _f END, "
        f"-2.0) AS f FROM (SELECT chunk_id, array_cosine_similarity(e, CAST(? AS FLOAT[{dim}])) "
        f"AS _f FROM {_vec_table(plan.collection)} WHERE {clause})) "
        "SELECT chunk_id FROM c WHERE _f IS NULL OR isnan(_f) OR f >= "
        "(SELECT min(f) FROM (SELECT f FROM c ORDER BY f DESC LIMIT ?)) - ?"
    )
    return sql, params


def _rescore_id_filter(n_ids: int) -> str:
    """The WHERE clause that finds `n_ids` rescore candidates by chunk_id (one list param)."""
    if n_ids <= _RESCORE_LIST_LOOKUP_MAX:
        return "list_contains(?::VARCHAR[], chunk_id)"
    return "chunk_id IN (SELECT unnest(?::VARCHAR[]))"


def _overfetch_sql(
    plan: SelectPlan, dim: int, *, typed: TypedKeys | None = None
) -> tuple[str, list[Any]]:
    """Stage 1 of an over-fetch search (#66): an unfiltered index search, then the filter.

    The inner statement is the unfiltered HNSW top-N (bound as the first embedding and limit);
    the filter and the top k are applied to those candidates in the shadow table, so only k
    ids reach the rescoring. Params: embedding, N, the filter's params, embedding, k.
    """
    assert plan.metadata_filter is not None
    inner = _ann_sql(plan, dim, with_filter=False)[0]
    clause, params = _compile_predicate(plan.metadata_filter, typed)
    sql = (
        f"SELECT chunk_id FROM {_vec_table(plan.collection)} "
        f"WHERE chunk_id IN ({inner}) AND ({clause}) "
        f"ORDER BY array_cosine_distance(e, CAST(? AS FLOAT[{dim}])) LIMIT ?"
    )
    return sql, params


def _exclusion_sql(plan: SelectPlan, id_count: int | None = None) -> tuple[str, list[Any]]:
    """Verify the strict relative margin in DOUBLE, keeping the positive score for ranking."""
    assert plan.exclusion is not None
    table = f'"{_table_name(plan.collection)}"'
    filters = []
    params: list[Any] = []
    if plan.metadata_filter is not None:
        clause, params = _compile_predicate(plan.metadata_filter)
        filters.append(clause)
    if id_count is not None:
        filters.append(_rescore_id_filter(id_count))
    where = " WHERE " + " AND ".join(filters) if filters else ""
    limit = " LIMIT ?" if (plan.candidate_limit is not None and plan.per_group is None) else ""
    sql = (
        f"WITH scores AS (SELECT rowid AS _rid, {_FULL_COLUMNS}, "
        "list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS _p, "
        "list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS _n "
        f"FROM {table}{where}), normalized AS ("
        f"SELECT _rid, {_FULL_COLUMNS}, "
        "CASE WHEN isfinite(_p) THEN _p ELSE 0.0 END AS pos, "
        "CASE WHEN isfinite(_n) THEN _n ELSE 0.0 END AS neg FROM scores) "
        f"SELECT {_FULL_COLUMNS}, pos, neg FROM normalized "
        f"WHERE pos - neg > ? ORDER BY pos DESC, _rid ASC{limit}"
    )
    return sql, params


def _float_exclusion_sql(plan: SelectPlan, dim: int, typed: TypedKeys) -> tuple[str, list[Any]]:
    """Keep every possibly eligible row near or above the guaranteed kth score (#112)."""
    where = ""
    params: list[Any] = []
    if plan.metadata_filter is not None:
        clause, params = _compile_predicate(plan.metadata_filter, typed)
        where = f" WHERE {clause}"
    vec = f"CAST(? AS FLOAT[{dim}])"
    sql = (
        "WITH approx AS MATERIALIZED (SELECT chunk_id, "
        f"array_cosine_similarity(e, {vec}) AS pos, array_cosine_similarity(e, {vec}) AS neg "
        f"FROM {_vec_table(plan.collection)}{where}), cutoff AS ("
        "SELECT CASE WHEN count(*) = ? THEN min(pos) END AS bound FROM ("
        "SELECT pos FROM approx WHERE isfinite(pos) AND isfinite(neg) "
        "AND CAST(pos AS DOUBLE) - neg > ? ORDER BY pos DESC LIMIT ?)) "
        "SELECT chunk_id FROM approx, cutoff "
        "WHERE NOT COALESCE(isfinite(pos) AND isfinite(neg), FALSE) "
        "OR (CAST(pos AS DOUBLE) - neg > ? AND (bound IS NULL OR pos >= bound - ?))"
    )
    return sql, params


def _postings_rows(
    chunks: Sequence[tuple[str, str, str]],
) -> tuple[list[str], list[str], list[str], list[int], list[int]]:
    """Tokenize (chunk_id, doc_id, content) once: postings columns + per-chunk token counts."""
    ids: list[str] = []
    docs: list[str] = []
    terms: list[str] = []
    tfs: list[int] = []
    lengths: list[int] = []
    for chunk_id, doc_id, content in chunks:
        tokens = _tokenize(content)
        lengths.append(len(tokens))
        for term, tf in Counter(tokens).items():
            ids.append(chunk_id)
            docs.append(doc_id)
            terms.append(term)
            tfs.append(tf)
    return ids, docs, terms, tfs, lengths


def _tokenize(text: str) -> list[str]:
    """Tokenize text with Hangul character bigrams to handle Korean particles/inflections."""
    normalized = unicodedata.normalize("NFC", text).lower()
    tokens: list[str] = []
    for word in _TOKEN_RE.findall(normalized):
        tokens.append(word)
        if len(word) >= 3 and _HANGUL_RE.search(word):
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def _bm25_scores(
    query: str,
    documents: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute BM25 relevance scores across candidate documents (Unicode/Korean aware)."""
    if not documents:
        return []
    query_terms = _tokenize(query)
    if not query_terms:
        return [0.0] * len(documents)

    tokenized_docs = [_tokenize(doc) for doc in documents]
    doc_count = len(tokenized_docs)
    avgdl = sum(len(d) for d in tokenized_docs) / doc_count if doc_count else 0.0
    if avgdl == 0.0:
        return [0.0] * doc_count

    df: Counter[str] = Counter()
    term_freqs: list[Counter[str]] = []
    for tokens in tokenized_docs:
        tf = Counter(tokens)
        term_freqs.append(tf)
        for term in tf:
            df[term] += 1

    scores: list[float] = []
    for tokens, tf in zip(tokenized_docs, term_freqs, strict=True):
        doc_len = len(tokens)
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            term_df = df[term]
            idf = math.log((doc_count - term_df + 0.5) / (term_df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * (freq * (k1 + 1.0)) / denom
        scores.append(score)
    return scores


def _bm25_scores_from_postings(
    query: str,
    chunk_ids: Sequence[str],
    lengths: Sequence[int],
    fetch_postings: Callable[[list[str]], list[tuple[str, str, int]]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Same scores as `_bm25_scores(query, contents)`, bit for bit, from stored postings.

    `chunk_ids`/`lengths` describe the candidate rows (the BM25 collection: df and avgdl
    are over these only). `fetch_postings(terms)` returns (chunk_id, term, tf) for the
    distinct query terms across the whole collection; non-candidates are ignored.
    """
    if not chunk_ids:
        return []
    query_terms = _tokenize(query)
    if not query_terms:
        return [0.0] * len(chunk_ids)
    doc_count = len(chunk_ids)
    avgdl = sum(lengths) / doc_count
    if avgdl == 0.0:
        return [0.0] * doc_count

    postings = fetch_postings(list(dict.fromkeys(query_terms)))
    if not postings:
        return [0.0] * doc_count
    position = {cid: i for i, cid in enumerate(chunk_ids)}
    df: Counter[str] = Counter()
    doc_tfs: dict[int, dict[str, int]] = {}
    for chunk_id, term, tf in postings:
        i = position.get(chunk_id)
        if i is None:
            continue
        doc_tfs.setdefault(i, {})[term] = tf
        df[term] += 1

    scores = [0.0] * doc_count
    for i, tf in doc_tfs.items():
        doc_len = lengths[i]
        score = 0.0
        for term in query_terms:  # same order and duplicates as _bm25_scores
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            term_df = df[term]
            idf = math.log((doc_count - term_df + 0.5) / (term_df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * (freq * (k1 + 1.0)) / denom
        scores[i] = score
    return scores


def _normalize_scores(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi > lo:
        return [(v - lo) / (hi - lo) for v in values]
    return [1.0 if v > 0 else 0.0 for v in values]


def _rrf_contributions(values: Sequence[float], k: int) -> list[float]:
    """1 / (k + rank) per candidate, rank 1-based by score descending; <= 0 contributes 0.

    sorted() is stable under reverse=True, so tied scores keep candidate (scan) order,
    the same tie rule as the final top-k selection.
    """
    out = [0.0] * len(values)
    for rank, i in enumerate(sorted(range(len(values)), key=values.__getitem__, reverse=True), 1):
        if values[i] > 0.0:
            out[i] = 1.0 / (k + rank)
    return out


def _hybrid_scores(plan: SelectPlan, vec: Sequence[float], bm25: Sequence[float]) -> list[float]:
    """Fuse per-candidate vector and BM25 scores, both in candidate order.

    weighted (default): weighted mean of min-max normalized scores.
    rrf: weighted mean of reciprocal-rank contributions 1 / (rrf_k + rank).
    """
    vw = plan.vector_weight if plan.vector_weight is not None else 0.7
    bw = plan.bm25_weight if plan.bm25_weight is not None else 0.3
    if plan.hybrid_fusion == "rrf":
        k = plan.rrf_k if plan.rrf_k is not None else 60
        vr = _rrf_contributions(vec, k)
        br = _rrf_contributions(bm25, k)
        return [(vw * v + bw * b) / (vw + bw) for v, b in zip(vr, br, strict=True)]
    return [
        (vw * vn + bw * bn) / (vw + bw)
        for vn, bn in zip(_normalize_scores(vec), _normalize_scores(bm25), strict=True)
    ]


def _type_class(value: Any) -> str | None:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int | float):
        return "num"
    if isinstance(value, str):
        return "str"
    return None


def _check_op(op: str) -> str:
    if op not in _OPS:
        raise ValueError(f"Unsupported comparison operator: {op!r}")
    return op


def _in_as_or(pred: InPredicate) -> BoolExpr:
    """IN (a, b) == (col = a OR col = b): one comparison semantic for SQL and Python."""
    return BoolExpr(
        op="OR",
        operands=tuple(ComparisonPredicate(pred.column, "=", v) for v in pred.values),
    )


# LIKE pattern tokens: a 1-character str is a literal, these two are the wildcards.
_LIKE_ANY_ONE = object()  # `_`
_LIKE_ANY_RUN = object()  # `%`
_LikeToken = str | object


@functools.lru_cache(maxsize=256)
def _like_tokens(pattern: str) -> tuple[_LikeToken, ...]:
    """Parse a LIKE pattern once, for both the SQL and the Python matcher.

    `%` is any run of characters (newlines included), `_` exactly one character (code
    point), a backslash makes the next character literal, and a trailing backslash is a
    literal backslash. Runs of `%` collapse into one.
    """
    tokens: list[_LikeToken] = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            tokens.append(pattern[i + 1])
            i += 2
            continue
        i += 1
        if ch == "%":
            if not tokens or tokens[-1] is not _LIKE_ANY_RUN:
                tokens.append(_LIKE_ANY_RUN)
        elif ch == "_":
            tokens.append(_LIKE_ANY_ONE)
        else:
            tokens.append(ch)
    return tuple(tokens)


def _like_sql_pattern(pattern: str) -> str:
    """The canonical pattern for DuckDB `LIKE ? ESCAPE '\\'`: every literal %, _ and \\ escaped.

    Canonicalizing also turns a trailing backslash, which DuckDB rejects, into `\\\\`.
    """
    out = []
    for tok in _like_tokens(pattern):
        if tok is _LIKE_ANY_RUN:
            out.append("%")
        elif tok is _LIKE_ANY_ONE:
            out.append("_")
        else:
            assert isinstance(tok, str)
            out.append("\\" + tok if tok in ("%", "_", "\\") else tok)
    return "".join(out)


def _like_segment_at(segment: tuple[_LikeToken, ...], value: str, pos: int) -> bool:
    return all(tok is _LIKE_ANY_ONE or tok == value[pos + k] for k, tok in enumerate(segment))


@functools.lru_cache(maxsize=256)
def _like_shift_and_masks(segment: tuple[_LikeToken, ...]) -> tuple[dict[str, int], int]:
    """Shift-And bit masks: bit k of masks[c] is set when token k matches c; `_` matches all."""
    wild = sum(1 << k for k, tok in enumerate(segment) if tok is _LIKE_ANY_ONE)
    masks: dict[str, int] = {}
    for k, tok in enumerate(segment):
        if tok is not _LIKE_ANY_ONE:
            assert isinstance(tok, str)
            masks[tok] = masks.get(tok, wild) | (1 << k)
    return masks, wild


def _like_shift_and(segment: tuple[_LikeToken, ...], value: str, start: int, end: int) -> int:
    """Leftmost match of `segment` within value[start:end], by bit-parallel Shift-And.

    Bit k of the state is set when the segment's first k + 1 tokens end at the current
    character, so the scan is one pass over the value at O(len(segment) / 30) per character
    (CPython's big-int digit size), whatever the data and pattern repeat.
    """
    masks, wild = _like_shift_and_masks(segment)
    hit = 1 << (len(segment) - 1)
    state = 0
    get = masks.get
    for i in range(start, end):
        state = ((state << 1) | 1) & get(value[i], wild)
        if state & hit:
            return i - len(segment) + 1
    return -1


def _like_find(segment: tuple[_LikeToken, ...], value: str, start: int, end: int) -> int:
    """Leftmost position in [start, end - len(segment)] where `segment` matches, else -1.

    A segment of literals only is found with str.find. One that mixes literals and `_`
    first locates its longest literal run with str.find (no occurrence: no match, cheaply),
    then Shift-And scans from there, so overlapping candidates cannot make it quadratic.
    """
    last = end - len(segment)
    if last < start:
        return -1
    best_at, best_len, run_at = 0, 0, 0
    for k, tok in enumerate([*segment, _LIKE_ANY_ONE]):
        if tok is _LIKE_ANY_ONE:
            if k - run_at > best_len:
                best_at, best_len = run_at, k - run_at
            run_at = k + 1
    if best_len == 0:  # only `_`: any position with room fits
        return start
    run = "".join(segment[best_at : best_at + best_len])  # type: ignore[arg-type]
    if best_len == len(segment):
        return value.find(run, start, end)
    found = value.find(run, start + best_at, last + best_at + best_len)
    if found < 0:
        return -1
    return _like_shift_and(segment, value, found - best_at, end)


def _like_match(pattern: str, value: str) -> bool:
    """Whole-value, case-sensitive LIKE match, the same as DuckDB's LIKE on code points.

    The `%`s split the pattern into fixed-length segments: the first must match at the
    start, the last at the end, and each middle one at its leftmost position after the
    previous one (leftmost is always safe, since segments have a fixed length). Literal-only
    segments are found with str.find, so long patterns and values stay fast.
    """
    tokens = _like_tokens(pattern)
    cuts = [i for i, tok in enumerate(tokens) if tok is _LIKE_ANY_RUN]
    bounds = zip([-1, *cuts], [*cuts, len(tokens)], strict=True)
    segments = [tokens[a + 1 : b] for a, b in bounds]
    if len(segments) == 1:  # no %
        return len(value) == len(tokens) and _like_segment_at(tokens, value, 0)
    first, *middle, last = segments
    tail = len(value) - len(last)
    if tail < len(first):
        return False
    if not _like_segment_at(first, value, 0) or not _like_segment_at(last, value, tail):
        return False
    pos = len(first)
    for segment in middle:
        found = _like_find(segment, value, pos, tail)
        if found < 0:
            return False
        pos = found + len(segment)
    return True


def _as_double(value: int | float) -> float:
    """A number as DuckDB's DOUBLE sees it (integers beyond 2**53 round; overflow is inf)."""
    try:
        return float(value)
    except OverflowError:  # only ints this large: their sign needs no float conversion
        return math.inf if value > 0 else -math.inf


def _json_path(col: str) -> str:
    return f"$.{col}"


def _join_relation(join: SemiJoinPredicate) -> str:
    # Fully qualify against the connected database; temporary tables must not shadow an ACL.
    suffix = f'.main."{_validate_ident(join.table)}"'
    return f"""query_table('"' || replace(current_database(), '"', '""') || '"{suffix}') AS j"""


def _join_where(join: SemiJoinPredicate) -> tuple[str, list[Any]]:
    clauses = []
    params = []
    for pred in join.conditions:
        col = f'j."{_validate_ident(pred.column)}"'
        if isinstance(pred.value, str):
            col += ' COLLATE "binary"'
        clauses.append(f"{col} {_check_op(pred.op)} ?")
        params.append(pred.value)
    return " AND ".join(clauses) if clauses else "TRUE", params


def _compile_predicate(pred: Predicate, typed: TypedKeys | None = None) -> tuple[str, list[Any]]:
    """Compile a metadata filter to SQL whose truth matches `_matches_predicate_in_memory`.

    `typed` (shadow-table queries only, #70) maps promoted metadata keys to typed columns:
    a comparison or LIKE whose value is of the column's type class reads the column
    instead of the JSON. The column is NULL exactly where the JSON predicate's type check
    fails, so the truth is the same. IS NULL and other type classes keep the JSON.

    Comparisons and IN may evaluate to NULL (absent key); under AND/OR in a WHERE that is
    the same as FALSE. NOT would turn NULL into NULL, not TRUE, so its operand is coalesced
    to FALSE first: every NOT is two-valued, exactly like Python's `not`.
    """
    if isinstance(pred, SemiJoinPredicate):
        column = _validate_ident(pred.column)
        key = _validate_ident(pred.key)
        where, params = _join_where(pred)
        return (
            f"""("{column}" COLLATE "binary" IN (SELECT j."{key}" COLLATE "binary" """
            f"FROM {_join_relation(pred)} WHERE {where}))",
            params,
        )

    if isinstance(pred, NullPredicate):
        col = _validate_ident(pred.column)
        if col in _BUILTIN_COLUMNS:  # NOT NULL columns
            return ("(1 = 1)", []) if pred.negated else ("(1 = 0)", [])
        jt = f"json_type(metadata, '{_json_path(col)}')"
        if pred.negated:
            return f"({jt} IS NOT NULL AND {jt} != 'NULL')", []
        return f"({jt} IS NULL OR {jt} = 'NULL')", []

    if isinstance(pred, LikePredicate):
        col = _validate_ident(pred.column)
        if not isinstance(pred.pattern, str):
            raise ValueError(f"LIKE pattern must be a string, got {pred.pattern!r}")
        neg = "NOT " if pred.negated else ""
        like = _like_sql_pattern(pred.pattern)
        if col in _BUILTIN_COLUMNS:
            return f"""({neg}(("{col}" COLLATE "binary") LIKE ? ESCAPE '\\'))""", [like]
        path = _json_path(col)
        value_sql = f"json_extract_string(metadata, '{path}')"
        type_ok = f"json_type(metadata, '{path}') = 'VARCHAR'"
        if typed and typed.get(col, ("", ""))[1] == "str":
            value_sql = typed[col][0]
            type_ok = f"{value_sql} IS NOT NULL"
        return (
            f"""COALESCE({type_ok} AND {neg}(({value_sql} COLLATE "binary") """
            f"""LIKE ? ESCAPE '\\'), FALSE)""",
            [like],
        )

    if isinstance(pred, NotExpr):
        clause, params = _compile_predicate(pred.operand, typed)
        return f"(NOT COALESCE({clause}, FALSE))", params

    if isinstance(pred, ComparisonPredicate):
        op = _check_op(pred.op)
        col = _validate_ident(pred.column)
        kind = _type_class(pred.value)
        if kind is None:
            raise ValueError(f"Unsupported filter value: {pred.value!r}")
        param: Any = _as_double(pred.value) if kind == "num" else pred.value
        if col in _BUILTIN_COLUMNS:  # VARCHAR columns
            if kind != "str":
                return "(1 = 0)", []
            return f'(("{col}" COLLATE "binary") {op} ?)', [param]
        if typed and typed.get(col, ("", ""))[1] == kind:
            column = typed[col][0]
            value_sql = f'({column} COLLATE "binary")' if kind == "str" else column
            type_ok = f"{column} IS NOT NULL"
            if kind == "num":
                type_ok += f" AND NOT isnan({column})"
            return f"({type_ok} AND {value_sql} {op} ?)", [param]
        path = f"$.{col}"
        if kind == "str":  # binary: a NOCASE default collation must not change the result
            value_sql = f"""(json_extract_string(metadata, '{path}') COLLATE "binary")"""
        else:
            sql_type = "BOOLEAN" if kind == "bool" else "DOUBLE"
            value_sql = f"TRY_CAST(json_extract(metadata, '{path}') AS {sql_type})"
        type_ok = f"json_type(metadata, '{path}') IN {_JSON_TYPES[kind]}"
        if kind == "num":
            # DuckDB orders NaN above every number (and NaN = NaN); Python compares it as
            # unordered. A NaN value therefore matches no comparison, in both paths.
            type_ok += f" AND NOT isnan({value_sql})"
        return f"({type_ok} AND {value_sql} {op} ?)", [param]

    if isinstance(pred, InPredicate):
        if not pred.values:
            return "(1 = 0)", []
        return _compile_predicate(_in_as_or(pred), typed)

    if isinstance(pred, BoolExpr):
        if pred.op not in ("AND", "OR"):
            raise ValueError(f"Unsupported boolean operator: {pred.op!r}")
        parts: list[str] = []
        params: list[Any] = []
        for operand in pred.operands:
            sql_part, sub_params = _compile_predicate(operand, typed)
            parts.append(sql_part)
            params.extend(sub_params)
        joined = f" {pred.op} ".join(parts)
        return f"({joined})", params

    raise ValueError(f"Unsupported filter predicate: {type(pred).__name__}")


def _matches_predicate_in_memory(pred: Predicate, hit: SearchHit) -> bool:
    """Evaluate a metadata predicate in Python for postfilter mode (same semantics as SQL)."""
    if isinstance(pred, ComparisonPredicate):
        actual = hit_field(hit, pred.column)
        kind = _type_class(actual)
        if kind is None or kind != _type_class(pred.value):
            return False
        if kind == "num":  # as DOUBLEs, like SQL: 2**53 + 1 == 2**53, and NaN never matches
            left = _as_double(actual)
            return not math.isnan(left) and bool(
                _OPS[_check_op(pred.op)](left, _as_double(pred.value))
            )
        return bool(_OPS[_check_op(pred.op)](actual, pred.value))

    if isinstance(pred, InPredicate):
        return bool(pred.values) and _matches_predicate_in_memory(_in_as_or(pred), hit)

    if isinstance(pred, NullPredicate):
        return (hit_field(hit, pred.column) is None) != pred.negated

    if isinstance(pred, LikePredicate):
        value = hit_field(hit, pred.column)
        if not isinstance(value, str) or not isinstance(pred.pattern, str):
            return False  # only strings match LIKE and NOT LIKE alike
        return _like_match(pred.pattern, value) != pred.negated

    if isinstance(pred, NotExpr):
        return not _matches_predicate_in_memory(pred.operand, hit)

    if isinstance(pred, BoolExpr):
        if pred.op == "AND":
            return all(_matches_predicate_in_memory(op, hit) for op in pred.operands)
        return any(_matches_predicate_in_memory(op, hit) for op in pred.operands)

    raise ValueError(f"Unsupported filter predicate: {type(pred).__name__}")


def _pushes_down_topk(plan: SelectPlan) -> bool:
    """SIMILAR TO with a LIMIT and no postfilter: DuckDB orders and limits the rows itself.

    A postfilter has to see every row before the limit, so it keeps the Python path.
    """
    return (
        plan.search is not None
        and plan.search.kind == "similar"
        and plan.candidate_limit is not None
        and plan.filter_mode != "postfilter"
        and plan.per_group is None
    )


def _pushes_down_per_group(plan: SelectPlan) -> bool:
    """SIMILAR TO with PER ... TOP and no postfilter: DuckDB runs exact ROW_NUMBER() window."""
    return (
        plan.search is not None
        and plan.search.kind == "similar"
        and plan.per_group is not None
        and plan.filter_mode != "postfilter"
    )


def _group_key_sql(col: str) -> str:
    """SQL partition expression matching `base._group_key`."""
    name = _validate_ident(col)
    if name in _BUILTIN_COLUMNS:
        return f'"{name}" COLLATE "binary"'
    path = _json_path(name)
    jt = f"json_type(metadata, '{path}')"
    return (
        f"CASE WHEN {jt} IS NULL OR {jt} = 'NULL' THEN NULL "
        f"WHEN {jt} = 'VARCHAR' THEN 's:' || json_extract_string(metadata, '{path}') "
        f"WHEN {jt} = 'BOOLEAN' THEN 'b:' || json_extract_string(metadata, '{path}') "
        f"ELSE 'n:' || CAST(CAST(json_extract(metadata, '{path}') AS DOUBLE) AS VARCHAR) END"
    )


def _late_materializes(plan: SelectPlan, use_postings: bool) -> bool:
    """KEYWORD/HYBRID with a LIMIT, BM25 postings and no postfilter: score a lean scan first.

    Stage 1 reads only what scoring needs (chunk_id, the cosine score for hybrid, the BM25
    token count); stage 2 fetches content and metadata for the top `candidate_limit` rows
    only. A postfilter needs every row's fields before scoring, so it keeps the full scan.
    """
    return (
        plan.search is not None
        and plan.search.kind in ("keyword", "hybrid")
        and plan.filter_mode != "postfilter"
        and plan.candidate_limit is not None
        and plan.per_group is None
        and use_postings
    )


def _build_select_sql(
    plan: SelectPlan, *, bm25_indexed: bool = False, single_scan: bool = False
) -> tuple[str, list[Any]]:
    """The candidate SQL statement both query() runs and explain_sql() shows.

    Returns the SQL and its params after the query embedding, which query() binds first
    for a vector search. Usually LIMIT is applied in Python after scoring and ordering, so
    it is not in the SQL. The exception is a SIMILAR TO that `_pushes_down_topk`: there
    DuckDB returns the top `candidate_limit` rows by cosine score, with ties in table-scan
    (`rowid`) order and NULL/NaN scores (zero vectors) as 0.0, which is exactly what the
    Python path computes, and the limit is the last param.
    With a BM25 index, keyword/hybrid search also reads each row's token count, and
    query() runs one more statement to look up the query terms' postings. When that search
    `_late_materializes`, this is only its stage-1 scoring scan (no content or metadata).
    `single_scan` (a small collection, see `CostConfig`) skips both two-stage shapes.
    """
    table = f'"{_table_name(plan.collection)}"'
    where_sql = ""
    params: list[Any] = []
    if plan.metadata_filter is not None and plan.filter_mode != "postfilter":
        clause, params = _compile_predicate(plan.metadata_filter)
        where_sql = f" WHERE {clause}"
    if _pushes_down_per_group(plan):
        assert plan.per_group is not None
        group_expr = _group_key_sql(plan.per_group.column)
        limit_sql = " LIMIT ?" if plan.candidate_limit is not None else ""
        sql = (
            "SELECT chunk_id, doc_id, source, content, metadata, vec_score FROM ("
            "SELECT _rid, chunk_id, doc_id, source, content, metadata, vec_score, "
            f"ROW_NUMBER() OVER (PARTITION BY {group_expr} "
            "ORDER BY vec_score DESC, _rid ASC) AS _rn "
            "FROM ("
            "SELECT rowid AS _rid, chunk_id, doc_id, source, content, metadata, "
            "COALESCE(CASE WHEN isnan(_vec) THEN 0.0 ELSE _vec END, 0.0) AS vec_score "
            "FROM ("
            "SELECT rowid, chunk_id, doc_id, source, content, metadata, "
            "list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS _vec "
            f"FROM {table}{where_sql}"
            ")"
            ")"
            f") WHERE _rn <= ? ORDER BY vec_score DESC, _rid ASC{limit_sql}"
        )
        out_params = [*params, plan.per_group.top_n]
        if plan.candidate_limit is not None:
            out_params.append(plan.candidate_limit)
        return sql, out_params
    if not single_scan and _pushes_down_topk(plan):
        sql = (
            "SELECT chunk_id, doc_id, source, content, metadata, "
            "COALESCE(CASE WHEN isnan(_vec) THEN 0.0 ELSE _vec END, 0.0) AS vec_score "
            "FROM (SELECT rowid AS _rid, chunk_id, doc_id, source, content, metadata, "
            f"list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS _vec FROM {table}"
            f"{where_sql}) ORDER BY vec_score DESC, _rid ASC LIMIT ?"
        )
        return sql, [*params, plan.candidate_limit]
    if not single_scan and _late_materializes(plan, bm25_indexed):
        assert plan.search is not None
        cols = "chunk_id"
        if plan.search.kind == "hybrid":
            cols += ", list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS vec_score"
        return f"SELECT {cols}, bm25_len FROM {table}{where_sql}", params
    cols = "chunk_id, doc_id, source, content, metadata"
    if plan.search is not None and plan.search.kind in ("similar", "hybrid"):
        cols += ", list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS vec_score"
    if bm25_indexed and plan.search is not None and plan.search.kind in ("keyword", "hybrid"):
        cols += ", bm25_len"
    return f"SELECT {cols} FROM {table}{where_sql}", params


def _build_delete_sql(plan: DeletePlan) -> list[tuple[str, list[Any]]]:
    """(postings delete, chunk delete) with their params; the chunk delete is the last one.

    The postings of the doomed chunks go first, selected by the same filter, so postings
    never outlive their chunk. chunk_ids are matched in binary collation: a NOCASE default
    must not take the postings of a chunk that differs only in case.

    The postings delete names chunk_id even without a filter: a same-named table that is
    not a postings table then fails to bind (and the transaction rolls back, as upsert does)
    instead of being emptied.
    """
    table = f'"{_table_name(plan.collection)}"'
    index = f'"{_postings_table(plan.collection)}"'
    if plan.metadata_filter is None:
        clause, params = "", []
    else:
        where, compiled = _compile_predicate(plan.metadata_filter)
        clause, params = f" WHERE {where}", list(compiled)
    return [
        (
            f'DELETE FROM {index} WHERE (chunk_id COLLATE "binary") IN '
            f'(SELECT (chunk_id COLLATE "binary") FROM {table}{clause})',
            list(params),
        ),
        (f"DELETE FROM {table}{clause}", list(params)),
    ]


def _finite(value: Any) -> float:
    """Cosine similarity is NULL/NaN for zero vectors (e.g. a token-less query): score 0."""
    if value is None or math.isnan(value):
        return 0.0
    return float(value)


class DuckDBBackend:
    """Local DuckDB-backed storage and retrieval engine."""

    def __init__(self, db_path: str = ":memory:", *, cost_config: CostConfig | None = None) -> None:
        self._conn = duckdb.connect(db_path)
        self._closed = False
        self.cost_config = cost_config or CostConfig()
        # Row count per collection for the size-aware path choice; dropped on every write.
        self._row_counts: dict[str, int] = {}
        self._conn.execute(
            f'CREATE TABLE IF NOT EXISTS "{_REGISTRY_TABLE}" (name VARCHAR PRIMARY KEY)'
        )
        # Older database files predate these columns.
        self._conn.execute(
            f'ALTER TABLE "{_REGISTRY_TABLE}" ADD COLUMN IF NOT EXISTS embed_model VARCHAR'
        )
        self._conn.execute(
            f'ALTER TABLE "{_REGISTRY_TABLE}" ADD COLUMN IF NOT EXISTS embed_dim INTEGER'
        )
        self._conn.execute(
            f'ALTER TABLE "{_REGISTRY_TABLE}" ADD COLUMN IF NOT EXISTS bm25_version INTEGER'
        )
        self._conn.execute(
            f'ALTER TABLE "{_REGISTRY_TABLE}" ADD COLUMN IF NOT EXISTS vector_index BOOLEAN'
        )
        # CREATE VECTOR INDEX state: whether vss loaded (None: not tried yet), why not, and
        # the collections whose shadow table is built and in sync in this process.
        self._vss_ok: bool | None = None
        self._vss_error = ""
        self._vec_built: set[str] = set()
        # Collection -> its shadow table's typed filter columns (#70), set when it is built.
        self._typed_keys: dict[str, dict[str, tuple[str, str]]] = {}
        # Collection -> {(filter SQL, params): selectivity} on the current sample (#66). A
        # collection is absent until its sample is drawn, and dropped on every write.
        self._selectivities: dict[str, dict[tuple[str, str], float]] = {}
        self._cached_flags: dict[str, bool] = {}  # vector_index per collection
        # Collection tables written before EXPAND WINDOW lack chunk_index. Migrate them here,
        # not on the next upsert, so an older file can be queried right away; their NULL
        # chunk_index falls back to rowid order.
        for (name,) in self._conn.execute(f'SELECT name FROM "{_REGISTRY_TABLE}"').fetchall():
            self._conn.execute(
                f'ALTER TABLE IF EXISTS "{_table_name(name)}" '
                "ADD COLUMN IF NOT EXISTS chunk_index INTEGER"
            )

    def _ensure_collection(
        self,
        collection: str,
        embed_model: str | None,
        embed_dim: int | None = None,
    ) -> str:
        tbl = _table_name(collection)
        row = self._conn.execute(
            f'SELECT embed_model, embed_dim FROM "{_REGISTRY_TABLE}" WHERE name = ?',
            [collection],
        ).fetchone()
        if row is not None:
            existing_model, existing_dim = row[0], row[1]
            if existing_model != embed_model:
                raise ValueError(
                    f"Collection '{collection}' is embedded with model "
                    f"{existing_model or 'default'!r}; cannot add chunks embedded with "
                    f"{embed_model or 'default'!r} (DROP the collection to change models)"
                )
            if existing_dim is not None and embed_dim is not None and existing_dim != embed_dim:
                raise ValueError(
                    f"Collection '{collection}' has embedding dimension {existing_dim}; "
                    f"cannot add chunks with dimension {embed_dim} "
                    f"(DROP the collection to change embedding dimensions)"
                )
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS "{tbl}" (
                chunk_id VARCHAR PRIMARY KEY,
                doc_id VARCHAR NOT NULL,
                source VARCHAR NOT NULL,
                content VARCHAR NOT NULL,
                embedding DOUBLE[] NOT NULL,
                metadata JSON NOT NULL,
                bm25_len INTEGER,
                chunk_index INTEGER
            )
            """
        )
        # Tables created before BM25 postings / EXPAND WINDOW lack these columns.
        self._conn.execute(f'ALTER TABLE "{tbl}" ADD COLUMN IF NOT EXISTS bm25_len INTEGER')
        self._conn.execute(f'ALTER TABLE "{tbl}" ADD COLUMN IF NOT EXISTS chunk_index INTEGER')
        self._conn.execute(
            f'INSERT OR IGNORE INTO "{_REGISTRY_TABLE}" (name, embed_model, embed_dim) '
            "VALUES (?, ?, ?)",
            [collection, embed_model, embed_dim],
        )
        if row is not None and row[1] is None and embed_dim is not None:
            self._conn.execute(
                f'UPDATE "{_REGISTRY_TABLE}" SET embed_dim = ? '
                "WHERE name = ? AND embed_dim IS NULL",
                [embed_dim, collection],
            )
        return tbl

    def _bm25_indexed(self, collection: str) -> bool:
        """True if the collection's BM25 postings were built with the current tokenizer."""
        row = self._conn.execute(
            f'SELECT bm25_version FROM "{_REGISTRY_TABLE}" WHERE name = ?', [collection]
        ).fetchone()
        return row is not None and row[0] == _BM25_INDEX_VERSION

    def _insert_postings(
        self, collection: str, ids: list[str], docs: list[str], terms: list[str], tfs: list[int]
    ) -> None:
        if not ids:
            return
        self._conn.execute(
            f'INSERT INTO "{_postings_table(collection)}" '
            "SELECT unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), "
            "unnest(?::INTEGER[])",
            [ids, docs, terms, tfs],
        )

    def _rebuild_postings(self, collection: str) -> None:
        """(Re)index every row of a collection; call inside the upsert transaction."""
        tbl = _table_name(collection)
        rows = self._conn.execute(f'SELECT chunk_id, doc_id, content FROM "{tbl}"').fetchall()
        ids, docs, terms, tfs, lengths = _postings_rows(rows)
        self._conn.execute(f'DELETE FROM "{_postings_table(collection)}"')
        self._insert_postings(collection, ids, docs, terms, tfs)
        if rows:
            self._conn.execute(
                f'UPDATE "{tbl}" SET bm25_len = l.n FROM '
                "(SELECT unnest(?::VARCHAR[]) AS id, unnest(?::INTEGER[]) AS n) AS l "
                f'WHERE "{tbl}".chunk_id = l.id',
                [[r[0] for r in rows], lengths],
            )

    def collection_embed_model(self, collection: str) -> str | None:
        """Embedding model recorded at ingest (None: provider default or no such collection)."""
        _validate_ident(collection)
        row = self._conn.execute(
            f'SELECT embed_model FROM "{_REGISTRY_TABLE}" WHERE name = ?', [collection]
        ).fetchone()
        return row[0] if row else None

    def collection_embed_dim(self, collection: str) -> int | None:
        """Embedding dimension recorded at ingest (None if unknown or no such collection)."""
        _validate_ident(collection)
        row = self._conn.execute(
            f'SELECT embed_dim FROM "{_REGISTRY_TABLE}" WHERE name = ?', [collection]
        ).fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def list_documents(self, collection: str) -> list[tuple[str, str]]:
        """(doc_id, source) of every document in the collection; [] if it does not exist."""
        if not self._collection_exists(collection):
            return []
        rows = self._conn.execute(
            f'SELECT DISTINCT doc_id, source FROM "{_table_name(collection)}" '
            "ORDER BY source, doc_id"
        ).fetchall()
        return [(str(d), str(s)) for d, s in rows]

    def metadata_keys(self, collection: str, *, sample: int = 5000) -> list[str]:
        """Metadata keys seen in (the first `sample` rows of) a collection, sorted.

        Used for editor hints (`ragsql ui`, #84); [] for a missing collection.
        """
        if not self._collection_exists(collection):
            return []
        rows = self._conn.execute(
            "SELECT DISTINCT unnest(json_keys(metadata)) AS k FROM "
            f'(SELECT metadata FROM "{_table_name(collection)}" LIMIT ?) ORDER BY k',
            [sample],
        ).fetchall()
        return [str(r[0]) for r in rows]

    def stored_embeddings(
        self, collection: str, contents: Sequence[str]
    ) -> dict[str, tuple[float, ...]]:
        """Stored embedding for each of `contents` already in the collection, keyed by content.

        Lets `INGEST` re-embed only chunks whose text changed (#79). Every row of a collection
        was embedded with its one recorded model, so equal text means an equal embedding.
        """
        if not contents or not self._collection_exists(collection):
            return {}
        rows = self._conn.execute(
            f'SELECT DISTINCT ON (content) content, embedding FROM "{_table_name(collection)}" '
            "WHERE content IN (SELECT unnest(?::VARCHAR[]))",
            [sorted(set(contents))],
        ).fetchall()
        return {str(content): tuple(float(x) for x in emb) for content, emb in rows}

    def has_collection(self, collection: str) -> bool:
        """True if the collection is registered in this database."""
        return self._collection_exists(collection)

    def _collection_exists(self, collection: str) -> bool:
        _validate_ident(collection)
        row = self._conn.execute(
            f'SELECT 1 FROM "{_REGISTRY_TABLE}" WHERE name = ?',
            [collection],
        ).fetchone()
        return row is not None

    def upsert_chunks(
        self,
        collection: str,
        chunks: Sequence[ChunkRecord],
        *,
        embed_model: str | None = None,
        replace_doc_ids: Sequence[str] = (),
    ) -> int:
        """Insert chunks, replacing every chunk of their documents and of `replace_doc_ids`.

        `replace_doc_ids` names documents that were re-read but produced no chunks (e.g. a
        file emptied since the last ingest): their old chunks are deleted too. Everything,
        including creating a new collection, happens in one transaction.
        """
        embed_dim: int | None = None
        if chunks:
            embed_dim = len(chunks[0].embedding)
            for c in chunks[1:]:
                if len(c.embedding) != embed_dim:
                    raise ValueError(
                        f"Inconsistent embedding dimensions in batch: expected {embed_dim}, "
                        f"got {len(c.embedding)}"
                    )
        ids, docs, terms, tfs, lengths = _postings_rows(
            [(c.chunk_id, c.doc_id, c.content) for c in chunks]
        )
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.source,
                c.content,
                [float(x) for x in c.embedding],
                json.dumps(c.metadata, ensure_ascii=False),
                n_tokens,
                c.chunk_index,
            )
            for c, n_tokens in zip(chunks, lengths, strict=True)
        ]
        doc_ids = sorted({c.doc_id for c in chunks} | set(replace_doc_ids))
        postings = _postings_table(collection)
        # Re-ingesting a document replaces all of its chunks (and postings), so a shrunken
        # or emptied file leaves no stale tail. One transaction, including the collection's
        # creation and registry row, so a failed upsert leaves nothing behind.
        self._row_counts.pop(collection, None)
        self._conn.begin()
        try:
            tbl = self._ensure_collection(collection, embed_model, embed_dim=embed_dim)
            if not doc_ids:
                self._conn.commit()
                return 0
            indexed = self._bm25_indexed(collection)
            if indexed:
                # An older ragsql writing to this file leaves rows without a token count or
                # postings; reindex the whole collection once to heal it.
                missing = self._conn.execute(
                    f'SELECT COUNT(*) FROM "{tbl}" WHERE bm25_len IS NULL'
                ).fetchone()
                indexed = missing is None or missing[0] == 0
            self._conn.execute(_POSTINGS_DDL.format(table=postings))
            self._conn.execute(
                f'DELETE FROM "{tbl}" WHERE doc_id IN (SELECT unnest(?::VARCHAR[]))', [doc_ids]
            )
            was_empty = False
            if not indexed:
                count_row = self._conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()
                was_empty = count_row is not None and count_row[0] == 0
            if rows:
                self._conn.executemany(
                    f"""
                    INSERT INTO "{tbl}"
                    (chunk_id, doc_id, source, content, embedding, metadata, bm25_len,
                     chunk_index)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            if indexed:
                self._conn.execute(
                    f'DELETE FROM "{postings}" WHERE doc_id IN (SELECT unnest(?::VARCHAR[]))',
                    [doc_ids],
                )
                self._insert_postings(collection, ids, docs, terms, tfs)
            else:
                if was_empty:  # nothing else to index: just the new chunks
                    self._conn.execute(f'DELETE FROM "{postings}"')
                    self._insert_postings(collection, ids, docs, terms, tfs)
                else:  # legacy or stale index: index the whole collection once
                    self._rebuild_postings(collection)
                self._conn.execute(
                    f'UPDATE "{_REGISTRY_TABLE}" SET bm25_version = ? WHERE name = ?',
                    [_BM25_INDEX_VERSION, collection],
                )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        dim = self.collection_embed_dim(collection)  # embed_dim is None without new chunks
        if collection in self._vec_built and dim is not None:
            # If the index was built before metadata keys existed, drop it so the next HNSW
            # query rebuilds the shadow with typed filter columns (#70).
            if (
                not self._typed_keys.get(collection)
                and self.cost_config.hnsw_typed_filter_keys > 0
                and any(c.metadata for c in chunks)
            ):
                self._drop_shadow(collection)
            else:
                # After the commit: one transaction cannot write to two databases.
                self._sync_shadow(
                    collection,
                    [
                        f"DELETE FROM {_vec_table(collection)} "
                        "WHERE doc_id IN (SELECT unnest(?::VARCHAR[]))",
                        f"INSERT INTO {_vec_table(collection)} "
                        f"{self._shadow_select(collection, dim)} "
                        "WHERE doc_id IN (SELECT unnest(?::VARCHAR[]))",
                    ],
                    [doc_ids],
                )
        return len(rows)

    def show_collections(self) -> list[CollectionInfo]:
        names = [
            row[0]
            for row in self._conn.execute(
                f'SELECT name FROM "{_REGISTRY_TABLE}" ORDER BY name'
            ).fetchall()
        ]
        infos: list[CollectionInfo] = []
        for name in names:
            tbl = _table_name(name)
            count_row = self._conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()
            count = int(count_row[0]) if count_row else 0
            infos.append(CollectionInfo(name=name, chunk_count=count))
        return infos

    def drop_collection(self, collection: str) -> bool:
        self._row_counts.pop(collection, None)
        if not self._collection_exists(collection):
            return False
        self._drop_shadow(collection)
        tbl = _table_name(collection)
        self._conn.begin()
        try:
            self._conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')
            self._conn.execute(f'DROP TABLE IF EXISTS "{_postings_table(collection)}"')
            self._conn.execute(
                f'DELETE FROM "{_REGISTRY_TABLE}" WHERE name = ?',
                [collection],
            )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return True

    def delete_chunks(self, plan: DeletePlan) -> int:
        """Delete the matching chunks and their BM25 postings in one transaction.

        Postings go first (selected by the same filter), so BM25 statistics, which are
        computed from the remaining rows and postings at query time, stay consistent.
        """
        if not self._collection_exists(plan.collection):
            raise KeyError(f"Collection '{plan.collection}' does not exist")
        self._row_counts.pop(plan.collection, None)
        self._conn.begin()
        try:
            # Files from before BM25 postings (#28) have no postings table: create the
            # (empty) table exactly as upsert does, so the name always resolves the same way
            # for both statements and no catalog lookup has to guess at it.
            self._conn.execute(_POSTINGS_DDL.format(table=_postings_table(plan.collection)))
            statements = _build_delete_sql(plan)
            for sql, params in statements[:-1]:
                self._conn.execute(sql, params)
            row = self._conn.execute(*statements[-1]).fetchone()
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        if plan.collection in self._vec_built:
            # The shadow table has no metadata to filter on: drop whatever left the collection.
            table = _table_name(plan.collection)
            self._sync_shadow(
                plan.collection,
                [
                    f'DELETE FROM {_vec_table(plan.collection)} WHERE (chunk_id COLLATE "binary") '
                    f'NOT IN (SELECT (chunk_id COLLATE "binary") FROM "{table}")'
                ],
                [],
            )
        return int(row[0]) if row else 0

    # --- CREATE / DROP VECTOR INDEX (#12) ---

    def set_vector_index(self, collection: str, enabled: bool) -> bool:
        """Turn the collection's HNSW index on or off; False if it already was.

        The setting is stored in the file; the index itself lives in memory and is built here
        (or, after a reopen, on the first search that can use it).
        """
        if not self._collection_exists(collection):
            raise KeyError(f"Collection '{collection}' does not exist")
        if enabled and not self._load_vss():
            raise ValueError(
                "CREATE VECTOR INDEX needs DuckDB's vss extension, which could not be loaded: "
                f"{self._vss_error}"
            )
        if self._vector_index_on(collection) == enabled:
            return False
        self._conn.execute(
            f'UPDATE "{_REGISTRY_TABLE}" SET vector_index = ? WHERE name = ?',
            [enabled, collection],
        )
        self._drop_shadow(collection)
        self._cached_flags.pop(collection, None)
        if enabled:
            self._ensure_shadow(collection)
        return True

    def has_vector_index(self, collection: str) -> bool:
        """True if CREATE VECTOR INDEX is on for the collection (False if it does not exist)."""
        return self._vector_index_on(collection)

    def _vector_index_on(self, collection: str) -> bool:
        if collection in self._cached_flags:
            return self._cached_flags[collection]
        _validate_ident(collection)
        row = self._conn.execute(
            f'SELECT vector_index FROM "{_REGISTRY_TABLE}" WHERE name = ?', [collection]
        ).fetchone()
        on = bool(row and row[0])
        if row is not None:
            self._cached_flags[collection] = on
        return on

    def _load_vss(self) -> bool:
        """Load (installing on first use) DuckDB's vss extension once per connection."""
        if self._vss_ok is None:
            try:
                try:
                    self._conn.execute("LOAD vss")
                except duckdb.Error:
                    self._conn.execute("INSTALL vss")
                    self._conn.execute("LOAD vss")
                self._conn.execute(f"ATTACH IF NOT EXISTS ':memory:' AS {_VEC_DB}")
                self._conn.execute(f"SET hnsw_ef_search = {self.cost_config.hnsw_ef_search}")
                self._vss_ok = True
            except duckdb.Error as exc:
                self._vss_ok = False
                self._vss_error = f"{type(exc).__name__}: {exc}"
        return self._vss_ok

    def _hnsw_ready(self, plan: SelectPlan) -> int | None:
        """The embedding dimension if this search runs on the HNSW index, else None."""
        if not _uses_hnsw(plan) or not self._vector_index_on(plan.collection):
            return None
        dim = self.collection_embed_dim(plan.collection)
        if dim is None or not self._load_vss():
            return None  # nothing ingested yet, or vss is gone: exact search
        return dim

    def _choose_typed_keys(self, collection: str) -> dict[str, tuple[str, str]]:
        """Metadata keys to copy into typed shadow columns (#70), with their type class.

        The keys present in most rows of a fixed sample, at most `hnsw_typed_filter_keys`,
        each typed as its most common JSON type class. Only names a filter can use qualify.
        Which keys are chosen never changes a result, only which filters get faster.
        """
        limit = self.cost_config.hnsw_typed_filter_keys
        if limit == 0:
            return {}
        sample = (
            f'(SELECT metadata FROM "{_table_name(collection)}" '
            f"USING SAMPLE reservoir({_TYPED_KEYS_SAMPLE_ROWS} ROWS) REPEATABLE (70))"
        )
        counts = self._conn.execute(
            f"SELECT k, COUNT(*) AS n FROM (SELECT unnest(json_keys(metadata)) AS k FROM {sample}) "
            "GROUP BY k ORDER BY n DESC, k"
        ).fetchall()
        keys = [str(k) for k, _ in counts if _IDENT_RE.match(str(k)) and k not in _BUILTIN_COLUMNS]
        keys = keys[:limit]
        if not keys:
            return {}
        cols = ", ".join(
            f"COUNT(*) FILTER (WHERE json_type(metadata, '{_json_path(k)}') IN {_JSON_TYPES[kind]})"
            for k in keys
            for kind in ("num", "str", "bool")
        )
        row = self._conn.execute(f"SELECT {cols} FROM {sample}").fetchone() or ()
        chosen: dict[str, tuple[str, str]] = {}
        for i, key in enumerate(keys):
            by_kind = dict(zip(("num", "str", "bool"), row[3 * i : 3 * i + 3], strict=True))
            kind = max(by_kind, key=lambda c: by_kind[c])
            if by_kind[kind]:
                chosen[key] = (f"_m{len(chosen)}", kind)
        return chosen

    def _shadow_select(self, collection: str, dim: int) -> str:
        """The SELECT that fills the shadow table from the collection table (no WHERE)."""
        typed = "".join(
            f", {_typed_column_sql(key, kind)} AS {column}"
            for key, (column, kind) in self._typed_keys.get(collection, {}).items()
        )
        return (
            f"SELECT {_SHADOW_COLUMNS}, CAST(embedding AS FLOAT[{dim}]) AS e{typed} "
            f'FROM "{_table_name(collection)}"'
        )

    def _typed(self, collection: str) -> dict[str, tuple[str, str]]:
        return self._typed_keys.get(collection, {})

    def _ensure_shadow(self, collection: str) -> bool:
        """Build the shadow table and its HNSW index unless they are already in sync."""
        if collection in self._vec_built:
            return True
        dim = self.collection_embed_dim(collection)
        if dim is None or not self._load_vss():
            return False
        shadow = _vec_table(collection)
        self._conn.execute(f"DROP TABLE IF EXISTS {shadow}")
        self._typed_keys[collection] = self._choose_typed_keys(collection)
        self._conn.execute(f"CREATE TABLE {shadow} AS {self._shadow_select(collection, dim)}")
        self._conn.execute(
            f'CREATE INDEX "hnsw_{collection}" ON {shadow} USING HNSW (e) '
            "WITH (metric = 'cosine')"
        )
        self._vec_built.add(collection)
        self._selectivities.pop(collection, None)
        return True

    def _selectivity(self, plan: SelectPlan) -> float:
        """The share of rows the filter keeps, measured on a fixed sample of the shadow (#66).

        The sample is a reservoir of `_SELECTIVITY_SAMPLE_ROWS` rows, drawn with a fixed seed
        after the shadow is built or written to. A collection no larger than the sample is
        measured exactly. Each filter's estimate is kept until the next write.
        """
        assert plan.metadata_filter is not None
        sample = _vec_sample_table(plan.collection)
        known = self._selectivities.get(plan.collection)
        if known is None:
            self._conn.execute(
                f"CREATE OR REPLACE TABLE {sample} AS SELECT * EXCLUDE (e) "
                f"FROM {_vec_table(plan.collection)} "
                f"USING SAMPLE reservoir({_SELECTIVITY_SAMPLE_ROWS} ROWS) REPEATABLE (66)"
            )
            known = self._selectivities[plan.collection] = {}
        clause, params = _compile_predicate(plan.metadata_filter, self._typed(plan.collection))
        key = (clause, repr(params))
        if key not in known:
            if len(known) >= 256:  # many distinct filters between writes: start over
                known.clear()
            row = self._conn.execute(
                f"SELECT COUNT(*) FILTER (WHERE {clause}), COUNT(*) FROM {sample}", params
            ).fetchone()
            known[key] = row[0] / row[1] if row and row[1] else 0.0
        return known[key]

    def _supports_filtered_hnsw(self, plan: SelectPlan) -> bool:
        """DuckDB VSS cannot apply a predicate on multiple shadow columns in the index."""
        assert plan.metadata_filter is not None
        return (
            len(_physical_filter_columns(plan.metadata_filter, self._typed(plan.collection))) <= 1
        )

    def _hnsw_route(self, plan: SelectPlan) -> tuple[int, str, float | None, int | None] | None:
        """(dim, path, selectivity, over-fetch candidates) for an indexed search, else None.

        The path is "hnsw" (no filter), "overfetch", "filtered" or "exact" (#66).
        """
        dim = self._hnsw_ready(plan)
        if dim is None:
            return None
        if plan.metadata_filter is None:
            return dim, "hnsw", None, None
        if not self._ensure_shadow(plan.collection):
            return dim, "exact", None, None
        cfg = self.cost_config
        sel = self._selectivity(plan)
        k = plan.candidate_limit
        assert k is not None
        if sel >= cfg.hnsw_overfetch_min_selectivity:
            cap = cfg.hnsw_overfetch_max_candidates
            m = max(k, min(math.ceil(_OVERFETCH_FACTOR * k / sel), cap) if sel > 0 else cap)
            return dim, "overfetch", sel, m
        if sel >= cfg.hnsw_filtered_min_selectivity and self._supports_filtered_hnsw(plan):
            return dim, "filtered", sel, None
        return dim, "exact", sel, None

    def _drop_shadow(self, collection: str) -> None:
        self._vec_built.discard(collection)
        self._typed_keys.pop(collection, None)
        self._selectivities.pop(collection, None)
        self._cached_flags.pop(collection, None)
        if self._vss_ok:
            self._conn.execute(f"DROP TABLE IF EXISTS {_vec_table(collection)}")
            self._conn.execute(f"DROP TABLE IF EXISTS {_vec_sample_table(collection)}")

    def _sync_shadow(self, collection: str, statements: list[str], params: list[Any]) -> None:
        """Apply a committed write to the shadow table; on failure rebuild it on next use."""
        self._selectivities.pop(collection, None)  # the selectivity sample is redrawn lazily
        try:
            for sql in statements:
                self._conn.execute(sql, params if "?" in sql else [])
        except duckdb.Error:
            self._drop_shadow(collection)

    def _query_hnsw(
        self,
        plan: SelectPlan,
        route: tuple[int, str, float | None, int | None],
        query_embedding: list[float],
    ) -> list[SearchHit] | None:
        """Approximate top k by HNSW, rescored exactly; None to fall back to the exact path.

        The candidates are rescored with the same DOUBLE cosine the exact path uses and
        ordered by (score desc, rowid asc), so scores and tie order match exact search: only
        which rows make the top k is approximate. Over-fetch (#66) applies the filter to the
        unfiltered candidates in the shadow table, with the same compiled predicate as exact
        search. A short index search reruns exactly, using the FLOAT scan of the shadow
        (#72) unless `hnsw_float_exact_scan` is off. Short over-fetches can try filtered
        HNSW first with `hnsw_overfetch_fallback="filtered"` (#68).
        """
        dim, path, _, overfetch = route
        k = plan.candidate_limit
        assert k is not None
        if not any(query_embedding):
            # A zero query vector scores every row 0: exact search keeps scan order.
            return None
        if not self._ensure_shadow(plan.collection):
            return None
        if path == "exact":
            return self._float_exact(plan, dim, query_embedding)
        if path == "overfetch":
            sql, filter_params = _overfetch_sql(plan, dim, typed=self._typed(plan.collection))
            params = [query_embedding, overfetch, *filter_params, query_embedding, k]
        else:
            sql, filter_params = _ann_sql(plan, dim, typed=self._typed(plan.collection))
            params = [*filter_params, query_embedding, k]
        ids = [str(r[0]) for r in self._conn.execute(sql, params).fetchall()]
        if (
            path == "overfetch"
            and len(ids) < k
            and self.cost_config.hnsw_overfetch_fallback == "filtered"
            and self._supports_filtered_hnsw(plan)
        ):
            # Over-fetch came up short: the filter's rows lie away from the query, or the
            # sample overestimated them. Filtered HNSW does not depend on where they lie
            # (#68: far-cluster filters 20.3 -> 15.7 ms against an exact rerun).
            sql, filter_params = _ann_sql(plan, dim, typed=self._typed(plan.collection))
            ids = [
                str(r[0])
                for r in self._conn.execute(sql, [*filter_params, query_embedding, k]).fetchall()
            ]
        # Never return a short result. Without a filter, k rows exist unless the collection
        # is smaller. With one, how many rows match is unknown, so fewer than k candidates
        # always go to the exact path (which also returns a filter's every match when fewer
        # than k rows match).
        rows = self._row_count(plan.collection) or 0
        if len(ids) < (min(k, rows) if path == "hnsw" else k):
            return self._float_exact(plan, dim, query_embedding)
        return self._rescore(plan, ids, query_embedding)

    def _float_exact(
        self, plan: SelectPlan, dim: int, query_embedding: list[float]
    ) -> list[SearchHit] | None:
        """The exact filtered top k via a FLOAT scan of the shadow (#72); None for the DOUBLE
        exact path (no filter, or `hnsw_float_exact_scan` off)."""
        if plan.metadata_filter is None or not self.cost_config.hnsw_float_exact_scan:
            return None
        k = plan.candidate_limit
        assert k is not None
        sql, filter_params = _float_exact_sql(plan, dim, typed=self._typed(plan.collection))
        params = [query_embedding, *filter_params, k, _float_scan_margin(dim)]
        ids = [str(r[0]) for r in self._conn.execute(sql, params).fetchall()]
        return self._rescore(plan, ids, query_embedding)[:k] if ids else []

    def _rescore(
        self, plan: SelectPlan, ids: list[str], query_embedding: list[float]
    ) -> list[SearchHit]:
        """The candidates' full rows, scored with the exact DOUBLE cosine and ordered like
        exact search: (score desc, rowid asc)."""
        table = f'"{_table_name(plan.collection)}"'
        scored = self._conn.execute(
            "SELECT chunk_id, doc_id, source, content, metadata, "
            "COALESCE(CASE WHEN isnan(_vec) THEN 0.0 ELSE _vec END, 0.0) AS vec_score "
            "FROM (SELECT rowid AS _rid, chunk_id, doc_id, source, content, metadata, "
            f"list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS _vec FROM {table} "
            f"WHERE {_rescore_id_filter(len(ids))}) ORDER BY vec_score DESC, _rid ASC",
            [query_embedding, ids],
        ).fetchall()
        return [self._row_to_hit(r, score=float(r[5])) for r in scored]

    def _exclusion_candidates(self, plan: SelectPlan) -> int:
        k = plan.candidate_limit
        assert k is not None
        return max(k, min(max(100, 10 * k), self.cost_config.hnsw_overfetch_max_candidates))

    def query_excluding(
        self, plan: SelectPlan, positive: Sequence[float], negative: Sequence[float]
    ) -> tuple[list[SearchHit], str]:
        """Search by positive cosine subject to an exact DOUBLE exclusion check."""
        assert plan.exclusion is not None
        if not self._collection_exists(plan.collection):
            raise KeyError(f"Collection '{plan.collection}' does not exist")
        dim = self.collection_embed_dim(plan.collection)
        for vector in (positive, negative):
            if dim is not None and len(vector) != dim:
                raise ValueError(
                    f"Embedding dimension mismatch for collection '{plan.collection}': "
                    f"expected {dim}, got {len(vector)} (check your embedding provider/model)"
                )
        pos = [float(v) for v in positive]
        neg = [float(v) for v in negative]
        dim = self._hnsw_ready(plan)
        k = plan.candidate_limit
        if dim is not None and k is not None and any(pos) and self._ensure_shadow(plan.collection):
            ann, _ = _ann_sql(plan, dim, with_filter=False)
            m = self._exclusion_candidates(plan)
            ids = [str(r[0]) for r in self._conn.execute(ann, [pos, m]).fetchall()]
            hits = self._rescore_exclusion(plan, pos, neg, ids)
            if len(hits) >= k:
                return hits, f"HNSW over-fetch (candidates={m}) + DOUBLE margin"
            if self.cost_config.hnsw_float_exact_scan:
                sql, params = _float_exclusion_sql(plan, dim, self._typed(plan.collection))
                epsilon = _float_scan_margin(dim)
                delta = plan.exclusion.delta
                # The margin subtracts two cosines, so allow error on both sides.
                ids = [
                    str(r[0])
                    for r in self._conn.execute(
                        sql,
                        [
                            pos,
                            neg,
                            *params,
                            k,
                            delta + 2 * epsilon,
                            k,
                            delta - 2 * epsilon,
                            epsilon,
                        ],
                    ).fetchall()
                ]
                return (
                    self._rescore_exclusion(plan, pos, neg, ids),
                    f"HNSW over-fetch (candidates={m}) → FLOAT32 exact fallback + DOUBLE margin",
                )
            return (
                self._rescore_exclusion(plan, pos, neg),
                f"HNSW over-fetch (candidates={m}) → DOUBLE exact fallback + margin",
            )
        return self._rescore_exclusion(plan, pos, neg), "DOUBLE exact scan + margin"

    def _rescore_exclusion(
        self, plan: SelectPlan, pos: list[float], neg: list[float], ids: list[str] | None = None
    ) -> list[SearchHit]:
        assert plan.exclusion is not None
        if ids is not None and not ids:
            return []
        sql, params = _exclusion_sql(plan, len(ids) if ids is not None else None)
        args = [pos, neg, *params]
        if ids is not None:
            args.append(ids)
        args.append(plan.exclusion.delta)
        if plan.candidate_limit is not None and plan.per_group is None:
            args.append(plan.candidate_limit)
        hits = [
            replace(self._row_to_hit(r, score=r[5]), exclusion_scores=(r[5], r[6]))
            for r in self._conn.execute(sql, args).fetchall()
        ]
        if plan.per_group is not None:
            return apply_per_group(
                hits, plan.per_group.column, plan.per_group.top_n, plan.candidate_limit
            )
        return hits

    def explain_delete_sql(self, plan: DeletePlan) -> str:
        return ";\n".join(sql for sql, _ in _build_delete_sql(plan))

    def explain_sql(self, plan: SelectPlan) -> str:
        if plan.exclusion is not None:
            dim = self._hnsw_ready(plan)
            if dim is None:
                return _exclusion_sql(plan)[0]
            return "; ".join(
                (
                    _ann_sql(plan, dim, with_filter=False)[0],
                    _exclusion_sql(plan, self._exclusion_candidates(plan))[0],
                )
            )
        route = self._hnsw_route(plan)
        if route is not None and route[1] == "overfetch":
            return _overfetch_sql(plan, route[0], typed=self._typed(plan.collection))[0]
        if route is not None and route[1] != "exact":
            return _ann_sql(plan, route[0], typed=self._typed(plan.collection))[0]
        if route is not None and self._float_exact_applies(plan, route):
            return _float_exact_sql(plan, route[0], typed=self._typed(plan.collection))[0]
        use_postings = self._uses_postings(plan)
        single_scan = self._single_scan(plan, use_postings)
        return _build_select_sql(plan, bm25_indexed=use_postings, single_scan=single_scan)[0]

    def explain_path(self, plan: SelectPlan) -> str | None:
        """Which physical path a search takes and why (#59); None when there is no choice."""
        if plan.per_group is not None:
            prefix = "pre-search semijoin + " if plan.join is not None else ""
            if plan.exclusion is not None:
                return prefix + "DOUBLE exact scan + margin + per-group window"
            return prefix + "exact window (per-group top-N)"
        if plan.exclusion is not None:
            if self._hnsw_ready(plan) is not None:
                m = self._exclusion_candidates(plan)
                fallback = (
                    "FLOAT32 exact + DOUBLE margin"
                    if self.cost_config.hnsw_float_exact_scan
                    else "DOUBLE exact margin"
                )
                return f"HNSW over-fetch (candidates={m}) + DOUBLE margin; fallback: {fallback}"
            prefix = "pre-search semijoin + " if plan.join is not None else ""
            return prefix + "DOUBLE exact scan + margin"
        if plan.join is not None:
            scan = self._exact_path(plan)
            return f"pre-search semijoin + {scan or 'exact scan'}"
        route = self._hnsw_route(plan)
        if route is not None:
            _, path, sel, overfetch = route
            rows = self._row_count(plan.collection)
            if path == "hnsw":
                return f"hnsw (approximate, rows={rows})"
            if path == "overfetch":
                return (
                    f"hnsw over-fetch (approximate, selectivity~{sel:.3f}, "
                    f"candidates={overfetch}, rows={rows})"
                )
            if path == "filtered":
                return f"hnsw filtered (approximate, selectivity~{sel:.3f}, rows={rows})"
            if sel is not None:
                threshold = self.cost_config.hnsw_filtered_min_selectivity
                reason = (
                    f"selectivity~{sel:.3f} < {threshold:g}"
                    if sel < threshold
                    else f"filter reads multiple columns, selectivity~{sel:.3f}"
                )
                if self._float_exact_applies(plan, route):
                    return f"exact float32 scan + double rescore ({reason}, rows={rows})"
                exact = self._exact_path(plan)
                description = f"exact ({reason})"
                return f"{description}, {exact}" if exact else description
        return self._exact_path(plan)

    def _float_exact_applies(
        self, plan: SelectPlan, route: tuple[int, str, float | None, int | None]
    ) -> bool:
        """Whether an exact route on an indexed collection takes the FLOAT scan (#72)."""
        return (
            route[1] == "exact"
            and route[2] is not None  # selectivity known, so the shadow exists
            and plan.metadata_filter is not None
            and self.cost_config.hnsw_float_exact_scan
        )

    def _exact_path(self, plan: SelectPlan) -> str | None:
        """The exact path: a two-stage plan or a single scan (#59); None if neither applies."""
        use_postings = self._uses_postings(plan)
        pushed = _pushes_down_topk(plan)
        if not (pushed or _late_materializes(plan, use_postings)):
            return None
        two_stage = "top-k pushdown" if pushed else "late materialization"
        limit = self.cost_config.single_scan_max_rows
        if limit == 0:
            return f"{two_stage} (single scan disabled)"
        rows = self._row_count(plan.collection)
        if rows is None:
            return None
        if rows <= limit:
            return f"single scan (rows={rows} <= {limit})"
        return f"{two_stage} (rows={rows} > {limit})"

    def _row_count(self, collection: str) -> int | None:
        """The collection's row count, cached until the next write; None if it does not exist."""
        if collection in self._row_counts:
            return self._row_counts[collection]
        if not self._collection_exists(collection):
            return None
        row = self._conn.execute(f'SELECT COUNT(*) FROM "{_table_name(collection)}"').fetchone()
        count = int(row[0]) if row else 0
        self._row_counts[collection] = count
        return count

    def _single_scan(self, plan: SelectPlan, use_postings: bool) -> bool:
        """True when a two-stage path applies but the collection is small enough (#59)."""
        if not (_pushes_down_topk(plan) or _late_materializes(plan, use_postings)):
            return False
        limit = self.cost_config.single_scan_max_rows
        if limit == 0:
            return False
        rows = self._row_count(plan.collection)
        return rows is not None and rows <= limit

    def _uses_postings(self, plan: SelectPlan) -> bool:
        return (
            plan.search is not None
            and plan.search.kind in ("keyword", "hybrid")
            and self._bm25_indexed(plan.collection)
        )

    @contextmanager
    def join_snapshot(self, plan: SelectPlan) -> Iterator[None]:
        """Use one DuckDB snapshot for ACL checks, scoring and late projection."""
        self._conn.begin()
        try:
            self._validate_join(plan)
            yield
        except BaseException:
            self._conn.rollback()
            raise
        else:
            self._conn.commit()

    def _validate_join(self, plan: SelectPlan) -> None:
        join = plan.join
        assert join is not None
        if join.table == _REGISTRY_TABLE or join.table.startswith(("col_", "bm25_")):
            raise PlanError("JOIN requires a regular DuckDB table")
        schema = dict(
            self._conn.execute(
                "SELECT column_name, data_type FROM duckdb_columns() "
                "WHERE database_name = current_database() AND schema_name = 'main' "
                "AND lower(table_name) = ? AND table_oid IN ("
                "SELECT table_oid FROM duckdb_tables() "
                "WHERE database_name = current_database() AND schema_name = 'main')",
                [join.table],
            ).fetchall()
        )
        schema = {name.lower(): type_name for name, type_name in schema.items()}
        if not schema:
            raise PlanError(f"JOIN table {join.table!r} does not exist in the main schema")
        for col in (join.key, *plan.join_columns, *(p.column for p in join.conditions)):
            if col not in schema:
                raise PlanError(f"Unknown JOIN column {join.table}.{col}")
        if schema[join.key] != "VARCHAR":
            raise PlanError("The regular table's JOIN key must be VARCHAR")
        for condition in join.conditions:
            sql_type = schema[condition.column]
            kind = _type_class(condition.value)
            type_matches = (
                (kind == "str" and sql_type == "VARCHAR")
                or (kind == "bool" and sql_type == "BOOLEAN")
                or (
                    kind == "num"
                    and sql_type.startswith(
                        (
                            "DECIMAL",
                            "FLOAT",
                            "DOUBLE",
                            "INTEGER",
                            "TINYINT",
                            "SMALLINT",
                            "BIGINT",
                            "HUGEINT",
                            "UINTEGER",
                            "UTINYINT",
                            "USMALLINT",
                            "UBIGINT",
                            "UHUGEINT",
                        )
                    )
                )
            )
            if not type_matches:
                raise PlanError(
                    f"JOIN filter literal does not match {join.table}.{condition.column}"
                )

    def project_join(self, plan: SelectPlan, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Fetch joined columns for the winning keys with the same right-hand predicates."""
        join = plan.join
        assert join is not None
        keys = [hit_field(hit, join.column) for hit in hits]
        if not keys:
            return []
        cols = ", ".join(f'j."{_validate_ident(col)}"' for col in plan.join_columns)
        key = f"""j."{_validate_ident(join.key)}" COLLATE "binary" """
        where, params = _join_where(join)
        rows = self._conn.execute(
            f"SELECT DISTINCT {key}, {cols} FROM {_join_relation(join)} "
            f"WHERE {key} IN (SELECT unnest(?::VARCHAR[])) AND ({where})",
            [keys, *params],
        ).fetchall()
        by_key: dict[str, dict[str, Any]] = {}
        for value, *fields in rows:
            if value in by_key:
                raise PlanError(f"JOIN projection is ambiguous for a matching {join.key}")
            by_key[value] = dict(
                zip((f"{join.table}.{col}" for col in plan.join_columns), fields, strict=True)
            )
        return [replace(hit, joined=by_key[value]) for hit, value in zip(hits, keys, strict=True)]

    def query(
        self,
        plan: SelectPlan,
        query_embedding: Sequence[float] | None = None,
    ) -> list[SearchHit]:
        """Return first-stage candidates: filter -> score -> sort by score desc -> LIMIT.

        RERANK and ORDER BY on search results are the engine's job; a plain scan (no search,
        so no score) is ordered here so that ORDER BY ... LIMIT keeps the right rows.
        """
        if not self._collection_exists(plan.collection):
            raise KeyError(f"Collection '{plan.collection}' does not exist")
        if plan.join is not None and plan.filter_mode != "prefilter":
            raise PlanError("JOIN requires prefiltering")
        if plan.exclusion is not None:
            raise PlanError("NOT SIMILAR TO requires query_excluding with both embeddings")

        search = plan.search
        use_postings = self._uses_postings(plan)
        single_scan = self._single_scan(plan, use_postings)
        sql, params = _build_select_sql(plan, bm25_indexed=use_postings, single_scan=single_scan)
        has_vec = search is not None and search.kind in ("similar", "hybrid")
        if has_vec:
            if query_embedding is None:
                raise ValueError(f"query_embedding is required for {search.kind} search")
            expected_dim = self.collection_embed_dim(plan.collection)
            if expected_dim is not None and len(query_embedding) != expected_dim:
                raise ValueError(
                    f"Embedding dimension mismatch for collection '{plan.collection}': "
                    f"expected {expected_dim}, got {len(query_embedding)} "
                    f"(check your embedding provider/model)"
                )
            vector = [float(x) for x in query_embedding]
            route = self._hnsw_route(plan)
            if route is not None:
                hnsw_hits = self._query_hnsw(plan, route, vector)
                if hnsw_hits is not None:
                    return hnsw_hits
            params = [vector, *params]
        rows = self._conn.execute(sql, params).fetchall()

        if search is None:
            hits = [self._row_to_hit(r, score=0.0) for r in rows]
            if plan.metadata_filter is not None and plan.filter_mode == "postfilter":
                hits = [h for h in hits if _matches_predicate_in_memory(plan.metadata_filter, h)]
            hits = order_hits(plan, hits)
            if plan.candidate_limit is not None:
                hits = hits[: plan.candidate_limit]
            return hits

        if not single_scan and _pushes_down_topk(plan):
            # Already the top `candidate_limit` rows, score-descending, NaN/NULL as 0.0.
            return [self._row_to_hit(r, score=float(r[5])) for r in rows]
        if _pushes_down_per_group(plan):
            return [self._row_to_hit(r, score=float(r[5])) for r in rows]
        if not single_scan and _late_materializes(plan, use_postings):
            return self._query_late(plan, rows)

        vec = [_finite(r[5]) for r in rows] if has_vec else [0.0] * len(rows)
        # Postfilter runs *before* scoring, so BM25 IDF/avgdl and hybrid fusion (min-max
        # normalization or RRF ranks) see exactly the rows prefilter would. The in-memory predicate
        # needs real hits, so only this path materializes every fetched row.
        filtered_hits: list[SearchHit] | None = None
        if plan.metadata_filter is not None and plan.filter_mode == "postfilter":
            all_hits = [self._row_to_hit(r, score=0.0) for r in rows]
            keep = [
                i
                for i, h in enumerate(all_hits)
                if _matches_predicate_in_memory(plan.metadata_filter, h)
            ]
            filtered_hits = [all_hits[i] for i in keep]
            rows = [rows[i] for i in keep]
            vec = [vec[i] for i in keep]

        def fetch_postings(terms: list[str]) -> list[tuple[str, str, int]]:
            sql = (
                f'SELECT chunk_id, term, tf FROM "{_postings_table(plan.collection)}" '
                "WHERE term IN (SELECT unnest(?::VARCHAR[]))"
            )
            params: list[Any] = [terms]
            if plan.metadata_filter is not None:
                # Only the candidates' postings, so a selective filter does not pay for
                # every posting of a common term in the whole collection.
                sql += " AND chunk_id IN (SELECT unnest(?::VARCHAR[]))"
                params.append([str(r[0]) for r in rows])
            return self._conn.execute(sql, params).fetchall()

        def bm25() -> list[float]:
            assert search is not None
            lengths = [r[-1] for r in rows] if use_postings else []
            # Rows written by an older ragsql have no token count (and no postings).
            if (
                not use_postings
                or len(rows) < _BM25_POSTINGS_MIN_CANDIDATES
                or any(n is None for n in lengths)
            ):
                return _bm25_scores(search.query, [str(r[3]) for r in rows])
            return _bm25_scores_from_postings(
                search.query, [str(r[0]) for r in rows], lengths, fetch_postings
            )

        if search.kind == "similar":
            scores = vec
        elif search.kind == "keyword":
            scores = bm25()
        elif search.kind == "hybrid":
            scores = _hybrid_scores(plan, vec, bm25())
        else:
            raise ValueError(f"Unsupported search kind: {search.kind}")

        # Pick the candidates by score *before* building hits: heapq.nlargest is documented
        # to equal sorted(..., reverse=True)[:k], so ties keep scan order as before.
        k = plan.candidate_limit
        if plan.per_group is not None or k is None or k >= len(rows):
            order = sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
        else:
            order = heapq.nlargest(k, range(len(rows)), key=scores.__getitem__)
        if filtered_hits is not None:
            hits = [replace(filtered_hits[i], score=scores[i]) for i in order]
        else:
            hits = [self._row_to_hit(rows[i], score=scores[i]) for i in order]
        if plan.per_group is not None:
            return apply_per_group(hits, plan.per_group.column, plan.per_group.top_n, k)
        return hits

    def _fetch_by_chunk_ids(
        self, collection: str, columns: str, chunk_ids: Sequence[str]
    ) -> dict[str, tuple[Any, ...]]:
        """Rows keyed by chunk_id (column 0); the caller restores its own order."""
        if not chunk_ids:
            return {}
        rows = self._conn.execute(
            f'SELECT {columns} FROM "{_table_name(collection)}" '
            "WHERE chunk_id IN (SELECT unnest(?::VARCHAR[]))",
            [list(chunk_ids)],
        ).fetchall()
        return {str(r[0]): r for r in rows}

    def _query_late(self, plan: SelectPlan, rows: list[tuple[Any, ...]]) -> list[SearchHit]:
        """Score the stage-1 rows, pick the top k, then fetch only those rows in full.

        Stage-1 rows are (chunk_id, [vec_score,] bm25_len) in table-scan order, so scores,
        BM25 statistics, hybrid fusion and tie order are exactly the full-scan ones.
        The Python-BM25 fallback has to read every candidate's content anyway, so it reads
        the full rows once and skips stage 2: two statements in total, not three.
        """
        search = plan.search
        assert search is not None and plan.candidate_limit is not None
        chunk_ids = [str(r[0]) for r in rows]
        lengths = [r[-1] for r in rows]

        full_rows: dict[str, tuple[Any, ...]] | None = None
        if len(rows) < _BM25_POSTINGS_MIN_CANDIDATES or None in lengths:
            # Few candidates (re-tokenizing is cheaper) or rows written by an older ragsql
            # without a token count: fetch the candidates' full rows once, re-tokenize their
            # content in candidate order, and build the hits from the same rows.
            full_rows = self._fetch_by_chunk_ids(plan.collection, _FULL_COLUMNS, chunk_ids)
            bm25 = _bm25_scores(search.query, [str(full_rows[cid][3]) for cid in chunk_ids])
        else:

            def fetch_postings(terms: list[str]) -> list[tuple[str, str, int]]:
                sql = (
                    f'SELECT chunk_id, term, tf FROM "{_postings_table(plan.collection)}" '
                    "WHERE term IN (SELECT unnest(?::VARCHAR[]))"
                )
                params: list[Any] = [terms]
                if plan.metadata_filter is not None:
                    sql += " AND chunk_id IN (SELECT unnest(?::VARCHAR[]))"
                    params.append(chunk_ids)
                return self._conn.execute(sql, params).fetchall()

            bm25 = _bm25_scores_from_postings(search.query, chunk_ids, lengths, fetch_postings)

        if search.kind == "keyword":
            scores = bm25
        else:
            scores = _hybrid_scores(plan, [_finite(r[1]) for r in rows], bm25)

        k = plan.candidate_limit
        if k >= len(rows):
            order = sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
        else:
            order = heapq.nlargest(k, range(len(rows)), key=scores.__getitem__)
        winners = full_rows
        if winners is None:  # stage 2: only the top k rows in full
            winners = self._fetch_by_chunk_ids(
                plan.collection, _FULL_COLUMNS, [chunk_ids[i] for i in order]
            )
        return [self._row_to_hit(winners[chunk_ids[i]], score=scores[i]) for i in order]

    def expand_window(
        self, collection: str, hits: Sequence[SearchHit], window: int
    ) -> list[SearchHit]:
        """EXPAND WINDOW: fetch every seed's neighbours in one statement, then merge spans.

        A chunk's position is its rank in its document by chunk_index, then rowid: chunks
        without a chunk_index (older files, direct upsert_chunks calls) keep insertion order.
        """
        if not hits:
            return list(hits)
        table = f'"{_table_name(collection)}"'
        rows = self._conn.execute(
            "WITH ranked AS ("
            "SELECT doc_id, chunk_id, content, row_number() OVER ("
            "PARTITION BY doc_id ORDER BY chunk_index ASC NULLS LAST, rowid ASC) - 1 AS pos "
            f"FROM {table} WHERE doc_id IN (SELECT unnest(?::VARCHAR[]))), "
            "seeds AS (SELECT doc_id, pos FROM ranked "
            "WHERE chunk_id IN (SELECT unnest(?::VARCHAR[]))) "
            "SELECT r.doc_id, r.pos, r.chunk_id, r.content FROM ranked r "
            "WHERE EXISTS (SELECT 1 FROM seeds s "
            "WHERE s.doc_id = r.doc_id AND abs(r.pos - s.pos) <= ?) "
            "ORDER BY r.doc_id, r.pos",
            [sorted({h.doc_id for h in hits}), [h.chunk_id for h in hits], window],
        ).fetchall()
        return merge_windows(
            hits, window, [(str(d), int(p), str(c), str(t)) for d, p, c, t in rows]
        )

    def _row_to_hit(self, row: tuple[Any, ...], score: float) -> SearchHit:
        raw_meta = row[4]
        metadata = json.loads(raw_meta) if isinstance(raw_meta, str) else dict(raw_meta or {})
        return SearchHit(
            chunk_id=str(row[0]),
            doc_id=str(row[1]),
            source=str(row[2]),
            content=str(row[3]),
            metadata=metadata,
            score=score,
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._conn.close()
