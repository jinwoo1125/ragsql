"""Answer-quality benchmark for `ASK`: does RAGSQL retrieval improve the generated answer?

`run_eval.py` and `run_hard_eval.py` score retrieval only. This one feeds the same questions
(the `run_hard_eval.py` corpus and cases) to a generation model under several ways of building
its context, then scores the answer text with rules (no judge model):

    A  no context at all (the model's own knowledge; a floor)
    B  every chunk of the question's category in the prompt, unranked (no retrieval)
    C  plain retrieval: SIMILAR TO, top 3
    D1 KEYWORD MATCH, top 3
    D2 HYBRID MATCH (weighted), top 3
    D3 HYBRID MATCH (RRF), top 3
    D4 HYBRID + RERANK TOP 3
    D5 D4 + EXPAND WINDOW 1

Every retrieval condition uses the same `category = ...` filter as `run_hard_eval.py`, and B
gets the same scope, so conditions differ only in how context is chosen. The optimizer is not
a condition: it changes speed, not the rows.

Metrics (answerable questions): fact recall = the share of the gold facts found in the answer;
context recall = the same on the context text (so a wrong answer can be traced to retrieval or
to generation); exact = all facts found. For unanswerable variants (the gold chunks are
removed from the corpus) the metric is the refusal rate, from a keyword heuristic.

Runs offline with the mock providers by default (a smoke test of the harness: the mock LLM
echoes the first context chunk). Real models:

    uv run python benchmarks/run_answer_eval.py --provider ollama \\
        --embed-model embeddinggemma --llm-model llama3.1:8b qwen3:8b --json-out answers.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from run_eval import _make_embedder
from run_hard_eval import ALL_CASES, BUCKETS, HardCase, build_corpus

from ragsql import Engine, QueryResult
from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.cli import _PROVIDER_DEFAULTS, _RERANKER_DEFAULTS, _build_providers
from ragsql.providers import (
    EmbeddingProvider,
    LLMProvider,
    MockLLMProvider,
    MockRerankerProvider,
    OpenAICompatLLMProvider,
    RerankerProvider,
)

# --- gold facts ----------------------------------------------------------------------------
# Per query: the facts a correct answer states. A fact is a tuple of accepted spellings; it
# counts as found when any of them occurs (spaces, commas and case are ignored, and a number
# must not be the tail of a longer one: "5일" does not match "15일"). Spaces are ignored, so
# a short fact can match across a word break ("카드 사용" contains "카드사"): keep facts
# specific. At least one alternative per fact is taken from the gold chunk text (checked by
# the tests).
GOLD_FACTS: dict[str, tuple[tuple[str, ...], ...]] = {
    "2026년 연차 이월 한도": (("5일",),),
    "2025년 육아휴직 급여 상한": (("250만원", "2500000원"),),
    "ERR-4092 결제 게이트웨이 오류 처리": (("타임아웃", "timeout"), ("3회", "3번", "세번")),
    "API v2 지원 종료일": (("2025년12월31일", "2025-12-31", "2025.12.31", "12월31일"),),
    "SEC-2041 VPN 취약점 패치 기한": (("48시간", "48hours"),),
    "2026년 야근 식대 한도": (("15000원", "1만5천원"),),
    "2026년 2분기 법인카드 정산 마감일": (("7월5일", "7/5"),),
    "P1 장애 초기 응답 SLA": (("30분", "30minutes", "30min"),),
    "회사 그만둘 때 남은 휴가 돈으로 받는 법": (("연차수당",), ("최종급여", "마지막급여")),
    "서비스 멈추지 않고 DB 구조 바꾸는 방법": (
        ("expand-contract", "expandcontract", "expand/contract", "expandandcontract"),
    ),
    "비밀번호 말고 휴대폰으로 한 번 더 확인하기": (
        ("otp",),
        ("2단계", "이중", "two-factor", "2fa"),
    ),
    "출장 가서 쓴 밥값 돌려받기": (("영수증", "receipt"), ("3만원", "30000원")),
    "새 기능을 일부 사용자에게만 먼저 공개": (("피처플래그", "featureflag", "기능플래그"), ("5%",)),
    "아이 태어나면 아빠가 쉴 수 있는 기간": (("20일", "20days"),),
    "VPN 접속 장애 해결 방법": (("재설치", "reinstall"), ("재발급", "reissue")),
    "사내 VPN 접속 기록 보관 기간": (("90일", "90days"),),
    "프로덕션 배포 롤백 절차": (
        ("직전이미지", "이전이미지", "이미지태그", "previousimage", "직전태그", "이전태그"),
        ("원인분석", "회고", "rootcause"),
    ),
    "배포 금지 기간": (("12월20일", "12/20"), ("1월2일", "1/2")),
    "경비 청구 승인 지급 일정": (("팀장",), ("급여일", "다음달")),
    "법인카드 분실 신고": (
        ("카드사와", "카드사에", "카드회사", "cardissuer", "cardcompany"),
        ("재무팀", "financeteam"),
    ),
    "A/B 테스트 결과 공유 기한": (("3일", "3days"),),
    "A/B 테스트 표본 크기 산정": (("80%", "검정력80"),),
    "신규 입사자 온보딩 일정": (
        ("3일", "3days"),
        ("노트북", "laptop"),
        ("보안교육", "securitytraining"),
        ("멘토", "mentor"),
    ),
    "장애 회고 진행 단계": (
        ("타임라인", "timeline"),
        ("5whys", "fivewhys", "근본원인"),
        ("재발방지", "액션아이템", "actionitem"),
    ),
    "보안 사고 발견 시 신고와 조치": (("핫라인", "hotline", "보안팀"), ("비밀번호", "password")),
    "연말정산 영수증 제출 기한": (("1월15일", "1/15"), ("1월20일", "1/20")),
    "기능 출시 체크리스트": (
        ("qa", "회귀테스트"),
        ("릴리스노트", "releasenote"),
        ("24시간", "24hours"),
    ),
    "재택근무 신청 횟수와 근무 시간 규칙": (
        ("주2회", "2회", "twice", "2times"),
        ("오전10시", "10시", "10am"),
        ("오후4시", "4시", "4pm"),
    ),
}

# Cases that also run as unanswerable variants: their gold chunks are removed from the
# corpus, and near-duplicate decoys remain (other years, codes and tiers), so a model that
# answers anyway has to invent or borrow a value.
UNANSWERABLE = (
    "2026년 연차 이월 한도",
    "API v2 지원 종료일",
    "2026년 야근 식대 한도",
    "P1 장애 초기 응답 SLA",
    "사내 VPN 접속 기록 보관 기간",
    "법인카드 분실 신고",
    "A/B 테스트 결과 공유 기한",
    "보안 사고 발견 시 신고와 조치",
)
REFUSAL_MARKERS = (
    "없",
    "않",
    "모르",
    "알수",
    "언급",
    "제공되지",
    "확인할수",
    "not ",
    "no information",
    "cannot",
    "can't",
    "unable",
    "doesn't",
    "does not",
)


def _norm(text: str) -> str:
    return re.sub(r"[\s,]+", "", text).lower()


def _contains(haystack: str, needle: str) -> bool:
    """`needle` occurs in `haystack`, and a leading digit does not continue a longer number."""
    start = haystack.find(needle)
    while start != -1:
        if not (needle[0].isdigit() and start > 0 and haystack[start - 1].isdigit()):
            return True
        start = haystack.find(needle, start + 1)
    return False


def facts_found(text: str, facts: Sequence[Sequence[str]]) -> list[bool]:
    normalized = _norm(text)
    return [any(_contains(normalized, _norm(alt)) for alt in alts) for alts in facts]


def fact_recall(text: str, facts: Sequence[Sequence[str]]) -> float:
    found = facts_found(text, facts)
    return sum(found) / len(found)


def is_refusal(answer: str) -> bool:
    """Heuristic: the answer says it cannot answer. It does not judge whether it also guesses."""
    normalized = _norm(answer)
    return any(_norm(marker) in normalized for marker in REFUSAL_MARKERS)


# --- conditions ----------------------------------------------------------------------------


def _sql_str(text: str) -> str:
    return text.replace("'", "''")


def _select(collection: str, case: HardCase, predicate: str, tail: str) -> str:
    return (
        f"SELECT chunk_id, content, source FROM {collection} "
        f"WHERE category = '{case.category}' AND content {predicate} {tail}"
    )


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    kind: str  # "none" | "category" | "ask"
    select: Callable[[str, HardCase], str] | None = None


_HYBRID = "(vector_weight = 0.6, bm25_weight = 0.4"


def _pred(kind: str, case: HardCase) -> str:
    return f"{kind} '{_sql_str(case.query)}'"


CONDITIONS: tuple[Condition, ...] = (
    Condition("A", "no context", "none"),
    Condition("B", "whole category, unranked", "category"),
    Condition(
        "C",
        "vector top 3",
        "ask",
        lambda col, c: _select(col, c, _pred("SIMILAR TO", c), "LIMIT 3"),
    ),
    Condition(
        "D1",
        "keyword top 3",
        "ask",
        lambda col, c: _select(col, c, _pred("KEYWORD MATCH", c), "LIMIT 3"),
    ),
    Condition(
        "D2",
        "hybrid top 3",
        "ask",
        lambda col, c: _select(col, c, _pred("HYBRID MATCH", c) + f" {_HYBRID})", "LIMIT 3"),
    ),
    Condition(
        "D3",
        "hybrid RRF top 3",
        "ask",
        lambda col, c: _select(
            col, c, _pred("HYBRID MATCH", c) + f" {_HYBRID}, fusion = 'rrf')", "LIMIT 3"
        ),
    ),
    Condition(
        "D4",
        "hybrid + rerank 3",
        "ask",
        lambda col, c: _select(
            col, c, _pred("HYBRID MATCH", c) + f" {_HYBRID})", "LIMIT 10 RERANK TOP 3"
        ),
    ),
    Condition(
        "D5",
        "hybrid + rerank + window 1",
        "ask",
        lambda col, c: _select(
            col,
            c,
            _pred("HYBRID MATCH", c) + f" {_HYBRID})",
            "LIMIT 10 RERANK TOP 3 EXPAND WINDOW 1",
        ),
    ),
)
CONDITION_KEYS = tuple(c.key for c in CONDITIONS)


# --- corpora -------------------------------------------------------------------------------


def unanswerable_cases(cases: Sequence[HardCase] = ALL_CASES) -> list[HardCase]:
    return [c for c in cases if c.query in UNANSWERABLE]


def split_corpus(chunks: Sequence[ChunkRecord]) -> tuple[list[ChunkRecord], list[ChunkRecord]]:
    """(full corpus, corpus without the gold chunks of the unanswerable cases)."""
    gold = {cid for c in unanswerable_cases() for cid in c.relevant}
    return list(chunks), [c for c in chunks if c.chunk_id not in gold]


# --- running -------------------------------------------------------------------------------


class _RecordingLLM:
    """Wraps a provider: remembers the contexts it was given and how long generation took."""

    def __init__(self, inner: LLMProvider) -> None:
        self.inner = inner
        self.contexts: list[str] = []
        self.ms = 0.0

    def generate(self, question: str, contexts: Sequence[str], *, model: str | None = None) -> str:
        self.contexts = list(contexts)
        t0 = time.perf_counter()
        try:
            return self.inner.generate(question, contexts, model=model)
        finally:
            self.ms = (time.perf_counter() - t0) * 1000


def _new_engine(
    chunks: Sequence[ChunkRecord],
    embedder: EmbeddingProvider,
    reranker: RerankerProvider,
    llm: LLMProvider,
) -> Engine:
    full, reduced = split_corpus(chunks)
    backend = DuckDBBackend()
    backend.upsert_chunks("kb", full)
    backend.upsert_chunks("kbu", reduced)
    return Engine(backend=backend, embedder=embedder, reranker=reranker, llm=llm)


def _answer(
    engine: Engine, recorder: _RecordingLLM, cond: Condition, case: HardCase, collection: str
) -> tuple[str, float]:
    """The generated answer and the total milliseconds (retrieval + generation)."""
    t0 = time.perf_counter()
    if cond.kind == "none":
        answer = recorder.generate(case.query, [])
    elif cond.kind == "category":
        rows = engine.execute(
            f"SELECT content FROM {collection} WHERE category = '{case.category}'"
        )
        assert isinstance(rows, QueryResult)
        answer = recorder.generate(case.query, [r["content"] for r in rows.rows])
    else:
        assert cond.select is not None
        result = engine.execute(
            f"ASK '{_sql_str(case.query)}' WITH CONTEXT ({cond.select(collection, case)}) "
            "WITH CITATIONS"
        )
        answer = result.answer  # type: ignore[union-attr]
    return answer, (time.perf_counter() - t0) * 1000


def run_model(
    model: str,
    llm: LLMProvider,
    embedder: EmbeddingProvider,
    reranker: RerankerProvider,
    chunks: Sequence[ChunkRecord],
    *,
    conditions: Sequence[Condition] = CONDITIONS,
    cases: Sequence[HardCase] = ALL_CASES,
) -> dict[str, Any]:
    recorder = _RecordingLLM(llm)
    engine = _new_engine(chunks, embedder, reranker, recorder)
    t0 = time.perf_counter()
    try:
        recorder.generate("ping", ["pong"])  # untimed load of the model
        load_s = round(time.perf_counter() - t0, 1)
    except Exception as exc:  # report it instead of failing the whole comparison
        return {"model": model, "error": f"{type(exc).__name__}: {exc}"[:300], "runs": []}
    unanswerable = {c.query for c in unanswerable_cases(cases)}
    runs: list[dict[str, Any]] = []
    for cond in conditions:
        for case in cases:
            for answerable in (True, False):
                if not answerable and case.query not in unanswerable:
                    continue
                facts = GOLD_FACTS[case.query]
                run: dict[str, Any] = {
                    "condition": cond.key,
                    "bucket": case.bucket,
                    "query": case.query,
                    "answerable": answerable,
                }
                recorder.contexts, recorder.ms = [], 0.0
                try:
                    answer, total_ms = _answer(
                        engine, recorder, cond, case, "kb" if answerable else "kbu"
                    )
                except Exception as exc:
                    run["error"] = f"{type(exc).__name__}: {exc}"[:200]
                    runs.append(run)
                    continue
                context = "\n".join(recorder.contexts)
                run.update(
                    answer=answer[:400],
                    total_ms=round(total_ms, 1),
                    llm_ms=round(recorder.ms, 1),
                    context_chars=len(context),
                    context_recall=fact_recall(context, facts) if context else 0.0,
                    fact_recall=fact_recall(answer, facts),
                    refused=is_refusal(answer),
                )
                runs.append(run)
    return {"model": model, "load_s": load_s, "runs": runs, "summary": summarize(runs)}


# --- summaries -----------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def summarize(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in dict.fromkeys(r["condition"] for r in runs):
        rows = [r for r in runs if r["condition"] == key]
        ok = [r for r in rows if "error" not in r]
        ans = [r for r in ok if r["answerable"]]
        unans = [r for r in ok if not r["answerable"]]
        by_bucket = {
            b: _mean([r["fact_recall"] for r in ans if r["bucket"] == b])
            for b in BUCKETS
            if any(r["bucket"] == b for r in ans)
        }
        out[key] = {
            "answerable": len(ans),
            "fact_recall": _mean([r["fact_recall"] for r in ans]),
            "exact": _mean([float(r["fact_recall"] == 1.0) for r in ans]),
            "context_recall": _mean([r["context_recall"] for r in ans]),
            "bucket_fact_recall": by_bucket,
            "unanswerable": len(unans),
            "refusal_rate": _mean([float(r["refused"]) for r in unans]),
            "avg_ms": _mean([r["total_ms"] for r in ok]),
            "avg_llm_ms": _mean([r["llm_ms"] for r in ok]),
            "avg_context_chars": _mean([r["context_chars"] for r in ok]),
            "errors": len(rows) - len(ok),
        }
    return out


def _label(key: str) -> str:
    return next(f"{c.key} {c.label}" for c in CONDITIONS if c.key == key)


def print_report(results: Sequence[dict[str, Any]], meta: dict[str, Any]) -> None:
    print(
        f"Corpus: {meta['corpus_chunks']} chunks | Questions: {meta['answerable']} answerable + "
        f"{meta['unanswerable']} unanswerable | Embedder: {meta['embedder']} | "
        f"Reranker: {meta['reranker']}"
    )
    print(
        "Fact recall = gold facts found in the answer; context recall = in the context text; "
        "refusal = unanswerable variants answered with a refusal (keyword heuristic)."
    )
    for res in results:
        print(f"\n=== {res['model']} ===")
        if "error" in res:
            print(f"FAILED: {res['error']}")
            continue
        print(f"Model load: {res['load_s']} s")
        print(
            "| Condition | Fact recall | Exact | Context recall | Refusal (unanswerable) "
            "| Avg ms | Avg LLM ms | Avg context chars | Errors |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for key, m in res["summary"].items():
            print(
                f"| {_label(key)} | {m['fact_recall']:.2f} | {m['exact']:.2f} "
                f"| {m['context_recall']:.2f} | {m['refusal_rate']:.2f} | {m['avg_ms']:.0f} "
                f"| {m['avg_llm_ms']:.0f} | {m['avg_context_chars']:.0f} | {m['errors']} |"
            )
        print("\nFact recall by bucket:")
        print("| Condition | " + " | ".join(BUCKETS) + " |")
        print("| :--- | " + " | ".join("---:" for _ in BUCKETS) + " |")
        for key, m in res["summary"].items():
            cells = [f"{m['bucket_fact_recall'].get(b, float('nan')):.2f}" for b in BUCKETS]
            print(f"| {_label(key)} | " + " | ".join(cells) + " |")


# --- CLI -----------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RAGSQL answer-quality benchmark.")
    parser.add_argument("--provider", choices=["mock", "ollama", "openai"], default="mock")
    parser.add_argument("--embed-model", help="Embedding model (ollama/openai only).")
    parser.add_argument(
        "--llm-model", nargs="+", help="Generation model(s) to compare (ollama/openai only)."
    )
    parser.add_argument("--base-url", help="OpenAI-compatible base URL (ollama/openai only).")
    parser.add_argument("--reranker", choices=["mock", *_RERANKER_DEFAULTS], default="mock")
    parser.add_argument("--rerank-model", help="Reranker model (cohere/jina only).")
    parser.add_argument(
        "--distractors", type=int, default=30, help="Distractor chunks per category (default 30)."
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=CONDITION_KEYS,
        default=list(CONDITION_KEYS),
        help="Conditions to run (default: all).",
    )
    parser.add_argument(
        "--per-bucket", type=int, help="Only the first N questions of each bucket (a quick run)."
    )
    parser.add_argument(
        "--llm-timeout", type=float, default=300.0, help="Seconds per generation (default 300)."
    )
    parser.add_argument("--json-out", type=Path, help="Also write the results as JSON here.")
    args = parser.parse_args(argv)
    if args.provider == "mock" and (args.embed_model or args.base_url or args.llm_model):
        parser.error("--embed-model/--base-url/--llm-model need --provider ollama or openai")
    if args.provider != "mock" and not args.llm_model:
        parser.error("--llm-model is required with --provider ollama or openai")
    if args.reranker == "mock" and args.rerank_model:
        parser.error("--rerank-model needs --reranker cohere or jina")
    if args.distractors < 0:
        parser.error("--distractors must be >= 0")

    embedder = _make_embedder(args)
    reranker: RerankerProvider = _build_providers(
        "mock", None, None, args.reranker, args.rerank_model
    ).get("reranker", MockRerankerProvider())
    cases = [
        c
        for b in BUCKETS
        for c in [x for x in ALL_CASES if x.bucket == b][: args.per_bucket or None]
    ]
    chunks = build_corpus(embedder, args.distractors)
    conditions = [c for c in CONDITIONS if c.key in args.conditions]

    results = []
    for model in args.llm_model or ["mock"]:
        llm: LLMProvider
        if args.provider == "mock":
            llm = MockLLMProvider()
        else:
            default_url = _PROVIDER_DEFAULTS[args.provider][0]
            llm = OpenAICompatLLMProvider(
                base_url=args.base_url or default_url,
                api_key="" if args.provider == "ollama" else None,
                default_model=model,
                timeout=args.llm_timeout,
            )
        results.append(
            run_model(model, llm, embedder, reranker, chunks, conditions=conditions, cases=cases)
        )
    unanswerable = len(unanswerable_cases(cases))
    meta = {
        "corpus_chunks": len(chunks),
        "answerable": len(cases),
        "unanswerable": unanswerable,
        "provider": args.provider,
        "embedder": args.embed_model or "mock",
        "reranker": args.reranker,
        "conditions": [c.key for c in conditions],
    }
    print_report(results, meta)
    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps({"meta": meta, "models": results}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
