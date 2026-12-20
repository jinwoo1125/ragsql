"""Read opt-in tabular sources and turn each row into a chunkable document."""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import date, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from ragsql.ast import ScalarValue
from ragsql.chunker import (
    LoadReport,
    TextChunk,
    _matched_files,
    chunk_markdown,
    chunk_text,
    markdown_title,
)
from ragsql.planner import IngestPlan, PlanError, TabularOptions


def frame_source(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise PlanError("DataFrame source must be a non-empty name")
    return f"dataframe:{name}"


def _row_scope(source: str) -> str:
    return source.replace("%", "%25").replace(":", "%3A").replace("#", "%23")


def _frame_scope(source: str) -> str:
    return f"dataframe:{_row_scope(source.removeprefix('dataframe:'))}"


def is_tabular_document(doc_id: str, source: str, *, dataframe: bool = False) -> bool:
    scope = _frame_scope(source) if dataframe else _row_scope(source)
    return doc_id.startswith((f"{scope}::", f"{scope}#row="))


def load_tabular(
    plan: IngestPlan,
    *,
    base_dir: Path | None,
    allow_outside_root: bool,
    frame: Any = None,
) -> tuple[LoadReport, frozenset[str]]:
    options = plan.tabular
    assert options is not None
    root = (base_dir or Path.cwd()).resolve()
    doc_ids: list[str] = []
    chunks: list[TextChunk] = []
    loaded: set[str] = set()
    ignored: list[str] = []

    with duckdb.connect() as reader:
        if options.format == "dataframe":
            source = frame_source(plan.source)
            if frame is None:
                raise PlanError(f"DataFrame {plan.source!r} is not registered")
            try:
                reader.register("input_frame", frame)
            except duckdb.Error as exc:
                raise ValueError(f"Cannot read DataFrame {plan.source!r}: {exc}") from exc
            doc_ids, chunks = _table_chunks(
                reader.table("input_frame"), plan, source, scope=_frame_scope(source)
            )
            loaded.add(source)
        else:
            files, ignored = _matched_files(
                plan.source,
                base_dir,
                allow_outside_root,
                plan.respect_gitignore,
                allow_all_ignored=plan.sync,
            )
            for path, source, file_id in files:
                format_ = options.format or path.suffix.lower().removeprefix(".")
                if format_ == "csv":
                    text_types = {options.text_col: "VARCHAR"}
                    if options.id_col is not None:
                        text_types[options.id_col] = "VARCHAR"
                    relation = reader.read_csv(str(path), header=True, dtype=text_types)
                elif format_ == "parquet":
                    relation = reader.read_parquet(str(path))
                else:
                    raise PlanError(f"Tabular format for {source!r} must be CSV or Parquet")
                scope = None if path.is_relative_to(root) else f"external:{file_id}"
                file_docs, file_chunks = _table_chunks(relation, plan, source, scope=scope)
                doc_ids.extend(file_docs)
                chunks.extend(file_chunks)
                loaded.add(source)

    report = LoadReport(doc_ids, chunks, ignored=len(ignored), ignored_sources=frozenset(ignored))
    return report, frozenset(loaded)


def _table_chunks(
    relation: duckdb.DuckDBPyRelation,
    plan: IngestPlan,
    source: str,
    *,
    scope: str | None = None,
) -> tuple[list[str], list[TextChunk]]:
    options = plan.tabular
    assert options is not None
    names = relation.columns
    text_pos, id_pos, metadata = _columns(names, options, source)
    scope = scope or _row_scope(source)
    seen: set[str] = set()
    docs: list[str] = []
    chunks: list[TextChunk] = []
    for index, row in enumerate(relation.fetchall()):
        if id_pos is None:
            doc_id = f"{scope}#row={index}"
        else:
            identifier = row[id_pos]
            if (
                type(identifier) not in (str, int)
                or isinstance(identifier, str)
                and not identifier.strip()
            ):
                raise ValueError(f"{source}: row {index} needs a non-empty string or integer ID")
            doc_id = f"{scope}::{identifier}"
        if doc_id in seen:
            raise ValueError(f"{source}: row {index} repeats an ID")
        seen.add(doc_id)
        docs.append(doc_id)

        text = row[text_pos]
        if text is None or isinstance(text, str) and not text.strip():
            continue
        if not isinstance(text, str):
            raise ValueError(f"{source}: row {index} text_col must contain text")
        fields = {
            col: _metadata_value(row[pos], source, col)
            for col, pos in metadata
            if row[pos] is not None
        }
        for offset, (content, extra) in enumerate(_cell_pieces(text, plan, source)):
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}_{offset:04d}",
                    doc_id=doc_id,
                    source=source,
                    content=content,
                    index=offset,
                    metadata={**fields, **extra},
                )
            )
    return docs, chunks


def _columns(
    names: list[str], options: TabularOptions, source: str
) -> tuple[int, int | None, list[tuple[str, int]]]:
    metadata = options.metadata_cols
    if metadata is None:
        metadata = tuple(col for col in names if col not in (options.text_col, options.id_col))
    required = [options.text_col, *metadata]
    if options.id_col is not None:
        required.append(options.id_col)
    missing = set(required) - set(names)
    if missing:
        raise PlanError(f"{source}: missing tabular columns {', '.join(sorted(missing))}")
    return (
        names.index(options.text_col),
        names.index(options.id_col) if options.id_col is not None else None,
        [(col, names.index(col)) for col in metadata],
    )


def _metadata_value(value: Any, source: str, column: str) -> ScalarValue:
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, Decimal)):
        number = float(value)
        if math.isfinite(number):
            return number
    elif isinstance(value, (date, time)):
        return value.isoformat()
    elif isinstance(value, timedelta):
        return str(value)
    raise ValueError(f"{source}: unsupported metadata value in column {column!r}")


def _cell_pieces(
    text: str, plan: IngestPlan, source: str
) -> Iterator[tuple[str, dict[str, ScalarValue]]]:
    size, overlap = plan.chunk_size, plan.chunk_overlap
    markdown = plan.chunk_strategy == "markdown"
    if markdown and len(text.strip()) > size:
        sections = chunk_markdown(text, size=size, overlap=overlap)
    else:
        sections = [(piece, ()) for piece in chunk_text(text, size=size, overlap=overlap)]
    title = (markdown_title(text) if markdown else None) or source
    for piece, headings in sections:
        path = " > ".join(headings)
        if plan.chunk_prefix != "none":
            label = path if path and plan.chunk_prefix == "path" else title
            piece = f"[{label}]\n{piece}"
        yield piece, {"section": path} if path else {}
