"""Lark-based parser and AST transformer for RAGSQL v0.1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lark import Lark, Token, Transformer
from lark.exceptions import UnexpectedInput, VisitError

from ragsql.ast import (
    AskStatement,
    BoolExpr,
    ColumnExpr,
    ComparisonPredicate,
    DeleteStatement,
    DropCollectionStatement,
    ExecutableStatement,
    ExplainStatement,
    IngestStatement,
    InPredicate,
    JoinClause,
    LikePredicate,
    NotExpr,
    NullPredicate,
    OrderBy,
    PerGroupClause,
    Predicate,
    Projection,
    ProjExpr,
    RagPredicate,
    RerankClause,
    ScalarValue,
    ScoreExpr,
    SelectStatement,
    ShowCollectionsStatement,
    Statement,
    VectorIndexStatement,
)

_GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")
_PARSER = Lark(
    _GRAMMAR_PATH.read_text(encoding="utf-8"),
    parser="lalr",
    propagate_positions=True,
)


class ParseError(ValueError):
    """Raised when a RAGSQL query fails syntax parsing."""

    def __init__(self, message: str, line: int | None = None, column: int | None = None) -> None:
        self.line = line
        self.column = column
        if line is not None and column is not None:
            location = f" (line {line}, column {column})"
        else:
            location = ""
        super().__init__(f"Syntax error{location}: {message}")


def quote_sql_string(value: str) -> str:
    """Quote a string as a RAGSQL single-quoted literal.

    Backslashes are escaped before single quotes so the grammar's `\\'` / `\\\\`
    escapes never swallow the closing quote or alter literal backslashes.
    """
    return "'" + value.replace("\\", "\\\\").replace("'", "''") + "'"


def _unquote_sql_string(raw: str) -> str:
    """Undo `''`, `\\'` and `\\\\` escapes; any other backslash is kept as written.

    Keeping e.g. `\\d` or `C:\\docs` literal leaves regex-like text and Windows paths as
    the user typed them.
    """
    inner = raw[1:-1]
    out: list[str] = []
    i = 0
    while i < len(inner):
        ch = inner[i]
        nxt = inner[i + 1] if i + 1 < len(inner) else ""
        if (ch == "'" and nxt == "'") or (ch == "\\" and nxt in ("'", "\\")):
            out.append(nxt)
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


class _AstTransformer(Transformer[Token, Any]):
    def start(self, items: list[Any]) -> Statement:
        return items[0]

    def statement(self, items: list[Any]) -> Statement:
        return items[0]

    def executable_stmt(self, items: list[Any]) -> ExecutableStatement:
        return items[0]

    def analyze_flag(self, _items: list[Any]) -> bool:
        return True

    def explain_stmt(self, items: list[Any]) -> ExplainStatement:
        if len(items) == 2:
            return ExplainStatement(statement=items[1], analyze=True)
        return ExplainStatement(statement=items[0], analyze=False)

    def show_collections_stmt(self, _items: list[Any]) -> ShowCollectionsStatement:
        return ShowCollectionsStatement()

    def drop_collection_stmt(self, items: list[Any]) -> DropCollectionStatement:
        return DropCollectionStatement(collection=str(items[0]))

    def create_vector_index_stmt(self, items: list[Any]) -> VectorIndexStatement:
        return VectorIndexStatement(collection=str(items[0]), create=True)

    def drop_vector_index_stmt(self, items: list[Any]) -> VectorIndexStatement:
        return VectorIndexStatement(collection=str(items[0]), create=False)

    def delete_stmt(self, items: list[Any]) -> DeleteStatement:
        where = items[1][1] if len(items) == 2 else None
        return DeleteStatement(collection=str(items[0]), where=where)

    # --- INGEST ---

    def chunk_clause(self, items: list[Any]) -> tuple[str, dict[str, ScalarValue]]:
        return ("chunk", items[0])

    def embed_clause(self, items: list[Any]) -> tuple[str, str]:
        return ("embed", _unquote_sql_string(str(items[0])))

    def metadata_clause(self, items: list[Any]) -> tuple[str, dict[str, ScalarValue]]:
        return ("metadata", items[0])

    def ingest_options(self, items: list[Any]) -> tuple[str, dict[str, ScalarValue]]:
        return ("options", items[0])

    def sync_flag(self, _items: list[Any]) -> tuple[str, bool]:
        return ("sync", True)

    def ingest_stmt(self, items: list[Any]) -> IngestStatement:
        source = _unquote_sql_string(str(items[0]))
        collection = str(items[1])
        chunk_options: dict[str, ScalarValue] = {}
        embed_model: str | None = None
        metadata: dict[str, ScalarValue] = {}
        sync = False
        options: dict[str, ScalarValue] = {}

        for tag, value in items[2:]:
            if tag == "chunk":
                chunk_options = value
            elif tag == "embed":
                embed_model = value
            elif tag == "metadata":
                metadata = value
            elif tag == "sync":
                sync = value
            elif tag == "options":
                options = value

        return IngestStatement(
            source=source,
            collection=collection,
            chunk_options=chunk_options,
            embed_model=embed_model,
            metadata=metadata,
            sync=sync,
            options=options,
        )

    # --- SELECT ---

    def star_proj(self, _items: list[Any]) -> tuple[Projection, ...]:
        return (Projection(expr="*"),)

    def projection_list(self, items: list[Any]) -> tuple[Projection, ...]:
        if len(items) == 1 and isinstance(items[0], tuple):
            return items[0]
        return tuple(items)

    def score_or_func(self, items: list[Token]) -> ScoreExpr:
        tok = items[0]
        if str(tok).upper() != "SCORE":
            raise ParseError(
                f"Unsupported function '{tok}()'. Only SCORE() is supported.",
                line=tok.line,
                column=tok.column,
            )
        return ScoreExpr()

    def col_ref(self, items: list[Any]) -> ColumnExpr:
        return ColumnExpr(name=str(items[0]))

    def projection(self, items: list[Any]) -> Projection:
        expr: ProjExpr = items[0]
        alias = str(items[1]) if len(items) == 2 else None
        return Projection(expr=expr, alias=alias)

    def where_clause(self, items: list[Any]) -> tuple[str, Predicate]:
        return ("where", items[0])

    def bool_expr(self, items: list[Predicate]) -> Predicate:
        if len(items) == 1:
            return items[0]
        return BoolExpr(op="OR", operands=tuple(items))

    def bool_term(self, items: list[Predicate]) -> Predicate:
        if len(items) == 1:
            return items[0]
        return BoolExpr(op="AND", operands=tuple(items))

    def bool_factor(self, items: list[Predicate]) -> Predicate:
        return items[0]

    def paren_expr(self, items: list[Predicate]) -> Predicate:
        return items[0]

    def column(self, items: list[Any]) -> str:
        return str(items[0])

    def not_column(self, items: list[Token]) -> str:
        return str(items[0])  # as written

    def not_expr(self, items: list[Predicate]) -> NotExpr:
        return NotExpr(operand=items[0])

    def similar_pred(self, items: list[Any]) -> RagPredicate:
        return RagPredicate(
            column=str(items[0]),
            kind="similar",
            query=_unquote_sql_string(str(items[1])),
        )

    def exclude_pred(self, items: list[Any]) -> RagPredicate:
        return RagPredicate(
            column=str(items[0]),
            kind="exclude",
            query=_unquote_sql_string(str(items[1])),
            options=items[2] if len(items) == 3 else {},
        )

    def keyword_pred(self, items: list[Any]) -> RagPredicate:
        return RagPredicate(
            column=str(items[0]),
            kind="keyword",
            query=_unquote_sql_string(str(items[1])),
        )

    def hybrid_pred(self, items: list[Any]) -> RagPredicate:
        options = items[2] if len(items) == 3 else {}
        return RagPredicate(
            column=str(items[0]),
            kind="hybrid",
            query=_unquote_sql_string(str(items[1])),
            options=options,
        )

    def comp_pred(self, items: list[Any]) -> ComparisonPredicate:
        return ComparisonPredicate(
            column=str(items[0]),
            op=str(items[1]),  # type: ignore[arg-type]
            value=items[2],
        )

    def literal_list(self, items: list[ScalarValue]) -> tuple[ScalarValue, ...]:
        return tuple(items)

    def in_pred(self, items: list[Any]) -> InPredicate:
        return InPredicate(column=str(items[0]), values=items[1])

    def is_null_pred(self, items: list[Any]) -> NullPredicate:
        return NullPredicate(column=str(items[0]))

    def is_not_null_pred(self, items: list[Any]) -> NullPredicate:
        return NullPredicate(column=str(items[0]), negated=True)

    def like_pred(self, items: list[Any]) -> LikePredicate:
        return LikePredicate(column=str(items[0]), pattern=items[1])

    def not_like_pred(self, items: list[Any]) -> LikePredicate:
        return LikePredicate(column=str(items[0]), pattern=items[1], negated=True)

    def asc_dir(self, _items: list[Any]) -> str:
        return "ASC"

    def desc_dir(self, _items: list[Any]) -> str:
        return "DESC"

    def order_clause(self, items: list[Any]) -> tuple[str, OrderBy]:
        direction = items[1] if len(items) == 2 else "ASC"
        return ("order", OrderBy(expr=items[0], direction=direction))

    def per_group_clause(self, items: list[Any]) -> tuple[str, PerGroupClause]:
        return ("per_group", PerGroupClause(column=str(items[0]), top_n=items[1]))

    def limit_clause(self, items: list[Token]) -> tuple[str, int]:
        return ("limit", int(str(items[0])))

    def rerank_clause(self, items: list[Token]) -> tuple[str, RerankClause]:
        if len(items) == 2:
            model = _unquote_sql_string(str(items[0]))
            top_k = int(str(items[1]))
        else:
            model = None
            top_k = int(str(items[0]))
        return ("rerank", RerankClause(top_k=top_k, model=model))

    def expand_clause(self, items: list[Any]) -> tuple[str, ScalarValue]:
        return ("expand", items[0])

    def collection_list(self, items: list[Token]) -> tuple[str, ...]:
        return tuple(str(item) for item in items)

    def qualified_column(self, items: list[Token]) -> str:
        return ".".join(str(item) for item in items)

    def join_clause(self, items: list[Any]) -> tuple[str, JoinClause]:
        if str(items[2]) != "=":
            raise ParseError("JOIN ON requires an equality comparison")
        return ("join", JoinClause(str(items[0]), items[1], items[3]))

    def select_stmt(self, items: list[Any]) -> SelectStatement:
        projections: tuple[Projection, ...] = items[0]
        collection, *other_collections = items[1]
        where: Predicate | None = None
        order_by: OrderBy | None = None
        per_group: PerGroupClause | None = None
        limit: int | None = None
        rerank: RerankClause | None = None
        expand_window: ScalarValue | None = None
        join = None

        for tag, value in items[2:]:
            if tag == "where":
                where = value
            elif tag == "order":
                order_by = value
            elif tag == "per_group":
                per_group = value
            elif tag == "limit":
                limit = value
            elif tag == "rerank":
                rerank = value
            elif tag == "expand":
                expand_window = value
            elif tag == "join":
                join = value

        return SelectStatement(
            projections=projections,
            collection=collection,
            where=where,
            order_by=order_by,
            per_group=per_group,
            limit=limit,
            rerank=rerank,
            expand_window=expand_window,
            other_collections=tuple(other_collections),
            join=join,
        )

    # --- ASK ---

    def model_clause(self, items: list[Token]) -> tuple[str, str]:
        return ("model", _unquote_sql_string(str(items[0])))

    def citations_flag(self, _items: list[Any]) -> tuple[str, bool]:
        return ("citations", True)

    def abstention_clause(self, items: list[ScalarValue]) -> tuple[str, ScalarValue]:
        return ("abstain_below", items[0])

    def ask_stmt(self, items: list[Any]) -> AskStatement:
        question = _unquote_sql_string(str(items[0]))
        context: SelectStatement = items[1]
        model: str | None = None
        with_citations = False
        abstain_below: ScalarValue | None = None

        for tag, value in items[2:]:
            if tag == "model":
                model = value
            elif tag == "citations":
                with_citations = value
            elif tag == "abstain_below":
                abstain_below = value

        return AskStatement(
            question=question,
            context=context,
            model=model,
            with_citations=with_citations,
            abstain_below=abstain_below,
        )

    # --- KV & Literals ---

    def kv_list(self, items: list[tuple[str, ScalarValue]]) -> dict[str, ScalarValue]:
        return dict(items)

    def kv_pair(self, items: list[Any]) -> tuple[str, ScalarValue]:
        return (str(items[0]), items[1])

    def string_lit(self, items: list[Token]) -> str:
        return _unquote_sql_string(str(items[0]))

    def float_lit(self, items: list[Token]) -> float:
        return float(str(items[0]))

    def int_lit(self, items: list[Token]) -> int:
        return int(str(items[0]))

    def true_lit(self, _items: list[Any]) -> bool:
        return True

    def false_lit(self, _items: list[Any]) -> bool:
        return False


_TRANSFORMER = _AstTransformer()


def parse(sql: str) -> Statement:
    """Parse a RAGSQL query string into an AST Statement."""
    if not sql or not sql.strip():
        raise ParseError("Empty query.", line=1, column=1)
    try:
        tree = _PARSER.parse(sql)
        return _TRANSFORMER.transform(tree)
    except UnexpectedInput as exc:
        context = exc.get_context(sql).strip()
        raise ParseError(
            f"Unexpected input near:\n{context}",
            line=exc.line,
            column=exc.column,
        ) from exc
    except RecursionError as exc:  # e.g. hundreds of nested parentheses or NOTs
        raise ParseError("Query is nested too deeply.", line=1, column=1) from exc
    except VisitError as exc:
        if isinstance(exc.orig_exc, RecursionError):
            raise ParseError("Query is nested too deeply.", line=1, column=1) from exc
        if isinstance(exc.orig_exc, ParseError):
            raise exc.orig_exc from exc
        raise
