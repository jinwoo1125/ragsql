"""Build a fixed RAGSQL retrieval shape shared by the optional adapters."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, Literal

from ragsql.ast import ScalarValue
from ragsql.parser import quote_sql_string

SearchMode = Literal["similar", "keyword", "hybrid"]
_SEARCH_OPERATORS = {"similar": "SIMILAR TO", "keyword": "KEYWORD MATCH", "hybrid": "HYBRID MATCH"}


def _identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"Invalid RAGSQL identifier {value!r}")
    return value


def _condition(column: str, value: ScalarValue | None) -> str:
    column = _identifier(column)
    if value is None:
        return f"{column} IS NULL"
    if isinstance(value, str):
        literal = quote_sql_string(value)
    elif type(value) is bool:
        literal = "TRUE" if value else "FALSE"
    elif type(value) is int:
        literal = str(value)
    elif type(value) is float and math.isfinite(value):
        literal = format(Decimal(str(value)), "f")
    else:
        raise ValueError(f"Invalid RAGSQL filter value for {column!r}")
    return f"{column} = {literal}"


class SearchQuery:
    def __init__(
        self,
        collection: str,
        *,
        mode: SearchMode,
        k: int,
        filters: Mapping[str, ScalarValue | None] | None,
        rerank_top: int | None,
        rerank_model: str | None,
        window: int | None,
    ) -> None:
        self.collection = _identifier(collection)
        if mode not in _SEARCH_OPERATORS:
            raise ValueError(f"Unknown retrieval mode {mode!r}")
        self.operator = _SEARCH_OPERATORS[mode]
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        self.filters = "".join(
            f" AND {_condition(column, value)}" for column, value in (filters or {}).items()
        )
        suffix = f" LIMIT {k}"
        if rerank_top is not None:
            if type(rerank_top) is not int or not 1 <= rerank_top <= k:
                raise ValueError("rerank_top must be a positive integer no greater than k")
            model_clause = f" BY {quote_sql_string(rerank_model)}" if rerank_model else ""
            suffix += f" RERANK{model_clause} TOP {rerank_top}"
        elif rerank_model is not None:
            raise ValueError("rerank_model requires rerank_top")
        if window is not None:
            if type(window) is not int or window < 1:
                raise ValueError("window must be a positive integer")
            suffix += f" EXPAND WINDOW {window}"
        self.suffix = suffix

    def __call__(self, query: str) -> str:
        return (
            f"SELECT * FROM {self.collection} WHERE content {self.operator} "
            f"{quote_sql_string(query)}{self.filters}{self.suffix}"
        )


def document_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row["metadata"],
        "source": row["source"],
        "doc_id": row["doc_id"],
        "chunk_id": row["chunk_id"],
        "score": row["score"],
    }
