"""benchmarks/run_answer_eval.py: gold facts, scoring rules, conditions and the offline run."""

from __future__ import annotations

import importlib
import json
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from ragsql.providers import MockEmbeddingProvider, MockLLMProvider, MockRerankerProvider

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.fixture(scope="module")
def ae() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(BENCH_DIR))
        return importlib.import_module("run_answer_eval")


@pytest.fixture(scope="module")
def hard() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(BENCH_DIR))
        return importlib.import_module("run_hard_eval")


def _chunk_texts(hard: ModuleType) -> dict[str, str]:
    return {hard._cid(d.doc_id, i): text for d in hard.ALL_DOCS for i, text in enumerate(d.chunks)}


# --- gold facts ----------------------------------------------------------------------------


def test_every_case_has_gold_facts_and_nothing_else(ae: ModuleType, hard: ModuleType) -> None:
    assert set(ae.GOLD_FACTS) == {c.query for c in hard.ALL_CASES}


def test_gold_facts_come_from_the_gold_chunks(ae: ModuleType, hard: ModuleType) -> None:
    # Every fact must be stated by the chunks the case marks relevant: a fact nobody can read
    # in the context would make a correct answer score 0.
    texts = _chunk_texts(hard)
    for case in hard.ALL_CASES:
        gold = "\n".join(texts[cid] for cid in case.relevant)
        for fact in ae.GOLD_FACTS[case.query]:
            assert ae.facts_found(gold, [fact]) == [True], (case.query, fact)


def test_gold_facts_are_normalized(ae: ModuleType) -> None:
    for facts in ae.GOLD_FACTS.values():
        for alts in facts:
            for alt in alts:
                assert alt == ae._norm(alt), alt  # no spaces, commas or capitals


def test_unanswerable_cases_exist_and_cover_each_difficulty(
    ae: ModuleType, hard: ModuleType
) -> None:
    cases = ae.unanswerable_cases()
    assert [c.query for c in cases] == [
        c.query for c in hard.ALL_CASES if c.query in ae.UNANSWERABLE
    ]
    assert len(cases) == len(ae.UNANSWERABLE) == 8
    assert {c.bucket for c in cases} >= {"code_year", "hard_negative", "multi_chunk"}


def test_unanswerable_corpus_cannot_answer_but_keeps_decoys(
    ae: ModuleType, hard: ModuleType
) -> None:
    chunks = hard.build_corpus(MockEmbeddingProvider(), 30)
    full, reduced = ae.split_corpus(chunks)
    gold = {cid for c in ae.unanswerable_cases() for cid in c.relevant}
    assert len(full) == len(chunks) and len(reduced) == len(chunks) - len(gold)
    assert gold.isdisjoint(c.chunk_id for c in reduced)
    for case in ae.unanswerable_cases():
        same_category = "\n".join(
            c.content for c in reduced if c.metadata["category"] == case.category
        )
        # The answer is not readable any more (at least one fact is gone) ...
        assert ae.fact_recall(same_category, ae.GOLD_FACTS[case.query]) < 1.0, case.query
    # ... while a near-duplicate decoy stays (the 2025 limit next to the removed 2026 one).
    assert "a_hr_2025_0000" in {c.chunk_id for c in reduced}


# --- scoring -------------------------------------------------------------------------------


def test_fact_recall_ignores_spacing_commas_and_case(ae: ModuleType) -> None:
    facts = (("15000원",), ("otp",))
    assert ae.fact_recall("한도는 15,000 원이며 OTP를 씁니다", facts) == 1.0
    assert ae.fact_recall("한도는 15,000 원입니다", facts) == 0.5
    assert ae.fact_recall("모르겠습니다", facts) == 0.0


def test_a_number_must_not_be_the_tail_of_a_longer_number(ae: ModuleType) -> None:
    assert ae.fact_recall("이월은 최대 15일입니다", (("5일",),)) == 0.0
    assert ae.fact_recall("이월은 최대 5일입니다", (("5일",),)) == 1.0
    assert ae.fact_recall("2025년에는 3일, 2026년에는 5일", (("5일",),)) == 1.0
    assert ae.fact_recall("15일이 아니라 5일입니다", (("5일",),)) == 1.0  # a later real match


def test_any_alternative_counts(ae: ModuleType) -> None:
    facts = (("타임아웃", "timeout"),)
    assert ae.fact_recall("The call hit a timeout", facts) == 1.0
    assert ae.fact_recall("결제 게이트웨이 타임아웃입니다", facts) == 1.0
    assert ae.facts_found("x", facts) == [False]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("제공된 문맥에는 주차장 요금 정보가 없습니다.", True),
        ("문서에서 확인할 수 없습니다", True),
        ("I cannot find that in the context.", True),
        ("The context does not contain the answer.", True),
        ("주차장 요금은 월 10만원입니다.", False),
        ("연차 이월은 최대 5일입니다.", False),
    ],
)
def test_refusal_heuristic(ae: ModuleType, answer: str, expected: bool) -> None:
    assert ae.is_refusal(answer) is expected


# --- conditions ----------------------------------------------------------------------------


def test_condition_keys_and_sql(ae: ModuleType, hard: ModuleType) -> None:
    assert ae.CONDITION_KEYS == ("A", "B", "C", "D1", "D2", "D3", "D4", "D5")
    case = hard.HardCase("hard_negative", "VPN 접속 장애 해결 방법", "security", ("c_sec_6_0000",))
    sql = {c.key: c.select("kb", case) for c in ae.CONDITIONS if c.select}
    assert set(sql) == {"C", "D1", "D2", "D3", "D4", "D5"}
    for text in sql.values():  # same scope for every retrieval condition
        assert "FROM kb WHERE category = 'security' AND content " in text
    assert "SIMILAR TO 'VPN" in sql["C"] and "KEYWORD MATCH" in sql["D1"]
    assert "fusion = 'rrf'" in sql["D3"] and "fusion" not in sql["D2"]
    assert sql["D4"].endswith("LIMIT 10 RERANK TOP 3")
    assert sql["D5"].endswith("LIMIT 10 RERANK TOP 3 EXPAND WINDOW 1")
    assert sql["C"].endswith("LIMIT 3") and sql["D2"].endswith("LIMIT 3")


def test_quotes_in_a_query_are_escaped(ae: ModuleType, hard: ModuleType) -> None:
    case = hard.HardCase("code_year", "it's a test", "hr", ("a_hr_2026_0000",))
    select = next(c for c in ae.CONDITIONS if c.key == "C").select
    assert "SIMILAR TO 'it''s a test'" in select("kb", case)


# --- running -------------------------------------------------------------------------------


def _run(ae: ModuleType, hard: ModuleType, llm: Any, **kwargs: Any) -> dict[str, Any]:
    embedder = MockEmbeddingProvider()
    chunks = hard.build_corpus(embedder, 5)
    cases = [c for b in hard.BUCKETS for c in [x for x in hard.ALL_CASES if x.bucket == b][:2]]
    res: dict[str, Any] = ae.run_model(
        "mock", llm, embedder, MockRerankerProvider(), chunks, cases=cases, **kwargs
    )
    return res


def test_offline_run_shape_and_invariants(ae: ModuleType, hard: ModuleType) -> None:
    res = _run(ae, hard, MockLLMProvider())
    summary = res["summary"]
    assert list(summary) == list(ae.CONDITION_KEYS)
    assert all(m["errors"] == 0 for m in summary.values())
    assert summary["A"]["fact_recall"] == 0.0 and summary["A"]["avg_context_chars"] == 0
    # B hands over the whole category, so the facts are always in the context ...
    assert summary["B"]["context_recall"] == 1.0
    # ... and it is by far the largest prompt.
    assert summary["B"]["avg_context_chars"] > 5 * summary["D2"]["avg_context_chars"]
    assert all(m["answerable"] == 8 for m in summary.values())
    assert all(m["unanswerable"] > 0 for m in summary.values())
    runs = res["runs"]
    assert {r["condition"] for r in runs} == set(ae.CONDITION_KEYS)
    one = next(r for r in runs if r["condition"] == "D2" and r["answerable"])
    assert {
        "answer",
        "total_ms",
        "llm_ms",
        "context_chars",
        "context_recall",
        "fact_recall",
    } <= set(one)
    assert one["llm_ms"] <= one["total_ms"]


def test_unanswerable_variants_search_the_reduced_corpus(ae: ModuleType, hard: ModuleType) -> None:
    res = _run(ae, hard, MockLLMProvider(), conditions=[c for c in ae.CONDITIONS if c.key == "B"])
    for run in res["runs"]:
        if not run["answerable"]:
            assert run["context_recall"] < 1.0, run["query"]  # the gold chunk is gone
        else:
            assert run["context_recall"] == 1.0


def test_a_failing_generator_is_reported_not_raised(ae: ModuleType, hard: ModuleType) -> None:
    class Flaky:
        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self, question: str, contexts: Sequence[str], *, model: str | None = None
        ) -> str:
            self.calls += 1
            if self.calls == 1:  # the load check passes
                return "pong"
            raise TimeoutError("too slow")

    res = _run(ae, hard, Flaky(), conditions=[c for c in ae.CONDITIONS if c.key in ("A", "C")])
    assert res["summary"]["A"]["errors"] > 0 and res["summary"]["C"]["errors"] > 0
    assert all("error" in r for r in res["runs"])


def test_an_unreachable_model_fails_the_entry_only(ae: ModuleType, hard: ModuleType) -> None:
    class Down:
        def generate(
            self, question: str, contexts: Sequence[str], *, model: str | None = None
        ) -> str:
            raise ConnectionError("no server")

    res = _run(ae, hard, Down())
    assert res["runs"] == [] and res["error"].startswith("ConnectionError")


# --- command line --------------------------------------------------------------------------


def test_main_writes_json_and_prints_tables(
    ae: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "answers.json"
    ae.main(
        [
            "--distractors",
            "3",
            "--per-bucket",
            "1",
            "--conditions",
            "A",
            "D2",
            "--json-out",
            str(out),
        ]
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["meta"]["conditions"] == ["A", "D2"]
    assert data["meta"]["answerable"] == 4 and data["meta"]["provider"] == "mock"
    assert [m["model"] for m in data["models"]] == ["mock"]
    assert list(data["models"][0]["summary"]) == ["A", "D2"]
    printed = capsys.readouterr().out
    assert "=== mock ===" in printed and "| D2 hybrid top 3 |" in printed
    assert "Fact recall by bucket" in printed


@pytest.mark.parametrize(
    "argv",
    [
        ["--llm-model", "x"],  # mock provider takes no model
        ["--provider", "ollama"],  # a real provider needs a model
        ["--distractors", "-1"],
        ["--rerank-model", "m"],
    ],
)
def test_main_rejects_bad_arguments(ae: ModuleType, argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        ae.main(argv)
