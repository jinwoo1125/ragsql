"""LlamaIndex retriever backed by RAGSQL. Install with `ragsql[llamaindex]`."""

from __future__ import annotations

from collections.abc import Mapping

from llama_index.core.callbacks import CallbackManager
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from ragsql.adapters._search import SearchMode, SearchQuery, document_metadata
from ragsql.ast import ScalarValue
from ragsql.async_engine import AsyncEngine
from ragsql.engine import Engine, QueryResult


class RAGSQLRetriever(BaseRetriever):
    """Retrieve RAGSQL chunks as ranked LlamaIndex nodes."""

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
        callback_manager: CallbackManager | None = None,
    ) -> None:
        super().__init__(callback_manager=callback_manager)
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
    def _nodes(result: QueryResult) -> list[NodeWithScore]:
        return [
            NodeWithScore(
                node=TextNode(
                    id_=row["chunk_id"], text=row["content"], metadata=document_metadata(row)
                ),
                score=row["score"],
            )
            for row in result.rows
        ]

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        result = self._engine._execute_sync(self._query(query_bundle.query_str))
        assert isinstance(result, QueryResult)
        return self._nodes(result)

    async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        result = await self._engine.execute(self._query(query_bundle.query_str))
        assert isinstance(result, QueryResult)
        return self._nodes(result)
