"""RAGSQL: RAG-native SQL query language and optimizer engine."""

from ragsql.async_engine import AsyncEngine
from ragsql.engine import (
    AskResult,
    Citation,
    CollectionsResult,
    DeleteResult,
    DropResult,
    Engine,
    ExplainResult,
    ExplainStep,
    IngestResult,
    QueryResult,
    ScoreDetail,
    VectorIndexResult,
)
from ragsql.parser import ParseError, parse
from ragsql.planner import PlanError, build_plan

__version__ = "0.11.0"

__all__ = [
    "AskResult",
    "AsyncEngine",
    "Citation",
    "CollectionsResult",
    "DeleteResult",
    "DropResult",
    "Engine",
    "ExplainResult",
    "ExplainStep",
    "IngestResult",
    "ParseError",
    "PlanError",
    "QueryResult",
    "ScoreDetail",
    "VectorIndexResult",
    "__version__",
    "build_plan",
    "parse",
]
