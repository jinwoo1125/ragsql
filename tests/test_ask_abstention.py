import asyncio
from collections.abc import Sequence

import pytest

from ragsql import AsyncEngine, Engine, PlanError
from ragsql.backends import ChunkRecord
from ragsql.cli import format_result
from ragsql.engine import AskResult, ExplainResult
from ragsql.ui import result_json


class FixedEmbedder:
    def embed(self, texts: Sequence[str], *, model: str | None = None) -> list[tuple[float, ...]]:
        return [(1.0, 0.0) if text == "known" else (0.0, 1.0) for text in texts]


class RecordingLLM:
    def __init__(self):
        self.contexts = []

    def generate(self, question, context, *, model=None):
        self.contexts.append((question, list(context), model))
        return "generated answer"


class RecordingReranker:
    def __init__(self):
        self.calls = 0

    def rerank(self, query, documents, *, top_k, model=None):
        self.calls += 1
        return [(0, 0.125)]


@pytest.fixture
def engine():
    value = Engine(embedder=FixedEmbedder(), llm=RecordingLLM(), reranker=RecordingReranker())
    try:
        value.backend.upsert_chunks(
            "kb",
            [
                ChunkRecord("manual", "doc", "manual.md", "A supported answer", (1.0, 0.0)),
                ChunkRecord("guide", "guide", "guide.md", "Another answer", (1.0, 0.0)),
            ],
        )
        yield value
    finally:
        value.close()


def ask(question="known", *, where="", rerank=False):
    search = f"content SIMILAR TO '{question}'"
    if where:
        search += f" AND {where}"
    rank = " RERANK TOP 1" if rerank else ""
    k = 2 if rerank else 1
    return f"ASK '{question}' WITH CONTEXT (SELECT content FROM kb WHERE {search} LIMIT {k}{rank})"


def test_opt_in_abstention_skips_rerank_and_generation_even_after_cache_warms(engine):
    sql = ask("unknown", rerank=True)
    plain = engine.execute(sql)
    assert isinstance(plain, AskResult)
    assert plain.answer == "generated answer"
    assert not plain.abstained
    assert plain.abstain_below is None
    assert "abstained" not in result_json(plain)
    assert engine.execute(sql).cache_hit

    gated = engine.execute(sql + " ABSTAIN BELOW 0.5 WITH CITATIONS")
    assert gated.abstained
    assert gated.context_confidence == 0.0
    assert gated.abstain_below == 0.5
    assert gated.citations == ()
    assert not gated.cache_hit
    assert len(engine.llm.contexts) == engine.reranker.calls == 1
    assert "ASK abstained" in format_result(gated)
    assert result_json(gated)["abstained"]
    assert result_json(gated)["context_confidence"] == 0.0


def test_gate_uses_pre_rerank_cosine_and_accepts_exact_threshold(engine):
    sql = ask(rerank=True) + " USING MODEL 'chosen' WITH CITATIONS"
    result = engine.execute(sql, abstain_below=1.0)
    assert not result.abstained
    assert result.context_confidence == result.abstain_below == 1.0
    assert result.citations[0].score == 0.125
    assert engine.llm.contexts == [("known", ["A supported answer"], "chosen")]
    assert engine.reranker.calls == 1


def test_empty_context_abstains_and_explain_records_decision(engine):
    sql = ask(where="source = 'missing.md'", rerank=True) + " ABSTAIN BELOW -1 WITH CITATIONS"
    plan = engine.execute("EXPLAIN " + sql)
    assert isinstance(plan, ExplainResult)
    assert "ask_abstention" in plan.applied_rules
    planned_steps = [s.name for s in plan.steps]
    assert planned_steps.index("BackendRetrieval") < planned_steps.index("AskAbstentionGate")
    assert planned_steps.index("AskAbstentionGate") < planned_steps.index("Rerank")

    analyzed = engine.execute("EXPLAIN ANALYZE " + sql)
    assert analyzed.result.abstained and analyzed.result.context_confidence is None
    assert analyzed.result.citations == ()
    steps = {s.name: s for s in analyzed.steps}
    assert "decision=abstain" in steps["AskAbstentionGate"].detail
    assert "LLMGenerate" not in steps and "Rerank" not in steps
    assert engine.llm.contexts == []


@pytest.mark.parametrize("value", ["TRUE", "'0.5'", "1.1", "-1.1"])
def test_invalid_sql_threshold(engine, value):
    with pytest.raises(PlanError, match="threshold between -1 and 1"):
        engine.execute(ask() + f" ABSTAIN BELOW {value}")


def test_rejects_unscored_context_and_duplicate_threshold(engine):
    with pytest.raises(PlanError, match="requires SIMILAR TO"):
        engine.execute(
            "ASK 'known' WITH CONTEXT (SELECT * FROM kb WHERE content KEYWORD MATCH 'known') "
            "ABSTAIN BELOW 0.5"
        )
    with pytest.raises(PlanError, match="once"):
        engine.execute(ask() + " ABSTAIN BELOW 0.1", abstain_below=0.5)
    with pytest.raises(PlanError, match="only available for ASK"):
        engine.execute("SELECT content FROM kb", abstain_below=0.5)


def test_async_python_gate(engine):
    async def run():
        result = await AsyncEngine(engine).execute(ask("unknown"), abstain_below=0.8)
        assert result.abstained and result.context_confidence == 0.0

    asyncio.run(run())
