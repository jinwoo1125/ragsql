"""LangChain retriever backed by RAGSQL. Install with `ragsql[langchain]`."""

from __future__ import annotations

from collections.abc import Mapping

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import PrivateAttr

from ragsql.adapters._search import SearchMode, SearchQuery, document_metadata
from ragsql.ast import ScalarValue
from ragsql.async_engine import AsyncEngine
from ragsql.engine import Engine, QueryResult


class RAGSQLRetriever(BaseRetriever):
    """Retrieve RAGSQL chunks as LangChain Documents, synchronously or asynchronously."""

    _engine: AsyncEngine = PrivateAttr()
    _query: SearchQuery = PrivateAttr()

    def __init__(
        self,
        engine: Engine | AsyncEngine,
        collection: str,
        *,
        mode: SearchMode = "similar",
        k: int = 5,
        filters: Mapping[str, ScalarValue | None] | None = None,
        rerank_top: int | None = None,
        rerank_model: str | None = None,
        window: int | None = None,
        tags: list[str] | None = None,
    ) -> None:
        super().__init__(tags=tags)
        self._engine = engine if isinstance(engine, AsyncEngine) else AsyncEngine(engine)
        self._query = SearchQuery(
            collection,
            mode=mode,
            k=k,
            filters=filters,
            rerank_top=rerank_top,
            rerank_model=rerank_model,
            window=window,
        )

    @staticmethod
    def _documents(result: QueryResult) -> list[Document]:
        return [
            Document(
                id=row["chunk_id"], page_content=row["content"], metadata=document_metadata(row)
            )
            for row in result.rows
        ]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        result = self._engine._execute_sync(self._query(query))
        assert isinstance(result, QueryResult)
        return self._documents(result)

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        result = await self._engine.execute(self._query(query))
        assert isinstance(result, QueryResult)
        return self._documents(result)
