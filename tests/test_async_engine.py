import asyncio
import threading

import pytest

from ragsql import AsyncEngine, Engine


def test_async_engine_context_and_file_ingest(tmp_path):
    (tmp_path / "handbook.csv").write_text("body,category\nvisitor policy,security\n")

    async def run():
        async with AsyncEngine(base_dir=tmp_path) as engine:
            ingest = await engine.ingest_table("handbook.csv", "kb", text_col="body")
            assert ingest.chunks_inserted == 1
            rows = await engine.execute("SELECT category FROM kb")
            assert rows.rows == ({"category": "security"},)
            await engine.clear_semantic_cache()

        await engine.close()
        with pytest.raises(RuntimeError, match="closed"):
            await engine.execute("SHOW COLLECTIONS")

    asyncio.run(run())


def test_cancellation_keeps_shared_engine_serialized():
    class GatedEngine(Engine):
        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.entered_second = threading.Event()
            self.release = threading.Event()

        def execute(self, sql, *, optimize=None, debug=False):
            if sql == "hold":
                self.started.set()
                if not self.release.wait(5):
                    raise TimeoutError("Test did not release the worker")
            else:
                self.entered_second.set()
            return super().execute("SHOW COLLECTIONS", optimize=optimize, debug=debug)

    async def run():
        engine = GatedEngine()
        a, b = AsyncEngine(engine), AsyncEngine(engine)
        try:
            first = asyncio.create_task(a.execute("hold"))
            assert await asyncio.to_thread(engine.started.wait, 3)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first

            next_query = asyncio.create_task(b.execute("next"))
            assert not await asyncio.to_thread(engine.entered_second.wait, 0.07)
            engine.release.set()
            await asyncio.wait_for(next_query, 3)
            assert engine.entered_second.is_set()
        finally:
            engine.release.set()
            await a.close()
        with pytest.raises(RuntimeError, match="closed"):
            await b.execute("SHOW COLLECTIONS")

    asyncio.run(run())


def test_async_dataframe_registration_and_ingestion():
    pandas = pytest.importorskip("pandas")

    async def run():
        async with AsyncEngine() as engine:
            frame = pandas.DataFrame({"text": ["old"]})
            await engine.ingest_dataframe(frame, "kb", source="data", text_col="text")
            await engine.register_dataframe("data", pandas.DataFrame({"text": ["new"]}))
            await engine.execute(
                "INGEST FROM 'data' INTO kb WITH (text_col='text', format='dataframe') SYNC"
            )
            assert (await engine.execute("SELECT content FROM kb")).rows == ({"content": "new"},)
            await engine.unregister_dataframe("data")

    asyncio.run(run())
