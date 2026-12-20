"""Async access to the synchronous engine on a serialized worker path."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

from ragsql.ast import ScalarValue
from ragsql.engine import Engine, ExecutionResult, IngestResult

P = ParamSpec("P")
T = TypeVar("T")


class AsyncEngine:
    """Run Engine operations off the event loop and serialize access to each Engine.

    Pass an existing Engine or its constructor options. Closing this wrapper closes the
    underlying engine. If an awaiting task is canceled after a synchronous operation starts,
    that operation finishes on the worker and keeps the lock until it is safe to proceed.
    """

    def __init__(self, engine: Engine | None = None, **engine_options: Any) -> None:
        if engine is not None and engine_options:
            raise TypeError("Pass an engine or engine constructor options")
        self._engine = engine if engine is not None else Engine(**engine_options)

    def _call(self, method: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
        with self._engine._async_lock:
            if self._engine._async_closed:
                raise RuntimeError("AsyncEngine is closed")
            return method(*args, **kwargs)

    def _execute_sync(
        self,
        sql: str,
        *,
        optimize: bool | None = None,
        debug: bool = False,
        abstain_below: float | None = None,
    ) -> ExecutionResult:
        if abstain_below is not None:
            return self._call(
                self._engine.execute,
                sql,
                optimize=optimize,
                debug=debug,
                abstain_below=abstain_below,
            )
        return self._call(self._engine.execute, sql, optimize=optimize, debug=debug)

    async def execute(
        self,
        sql: str,
        *,
        optimize: bool | None = None,
        debug: bool = False,
        abstain_below: float | None = None,
    ) -> ExecutionResult:
        return await asyncio.to_thread(
            self._execute_sync,
            sql,
            optimize=optimize,
            debug=debug,
            abstain_below=abstain_below,
        )

    async def ingest_table(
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
        return await asyncio.to_thread(
            self._call,
            self._engine.ingest_table,
            source,
            collection,
            text_col=text_col,
            id_col=id_col,
            metadata_cols=metadata_cols,
            chunk_options=chunk_options,
            embed_model=embed_model,
            sync=sync,
            respect_gitignore=respect_gitignore,
        )

    async def ingest_dataframe(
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
        return await asyncio.to_thread(
            self._call,
            self._engine.ingest_dataframe,
            frame,
            collection,
            source=source,
            text_col=text_col,
            id_col=id_col,
            metadata_cols=metadata_cols,
            chunk_options=chunk_options,
            embed_model=embed_model,
            sync=sync,
        )

    async def register_dataframe(self, name: str, frame: Any) -> None:
        await asyncio.to_thread(self._call, self._engine.register_dataframe, name, frame)

    async def unregister_dataframe(self, name: str) -> None:
        await asyncio.to_thread(self._call, self._engine.unregister_dataframe, name)

    async def clear_semantic_cache(self) -> None:
        await asyncio.to_thread(self._call, self._engine.clear_semantic_cache)

    async def close(self) -> None:
        await asyncio.to_thread(self._engine.close)

    async def __aenter__(self) -> AsyncEngine:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()
