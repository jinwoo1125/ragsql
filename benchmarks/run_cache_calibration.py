"""Semantic cache false positives and model-adaptive thresholds (#77).

The cache returns a stored result when a new query's embedding has cosine >= threshold
(0.95 before v0.11.0) with a cached query in the same scope. This measures, per embedding model:

- cosine distributions for paraphrase pairs (should hit), two kinds of hard negatives (must
  miss), and random query pairs;
- hit rate and false-positive rate at the fixed 0.95;
- the lowest threshold that keeps every hard negative below it (and the hit rate it leaves);
- calibration candidates from corpus statistics: mean + z*sigma of random chunk pairs, and
  a high percentile of them;
- a cheap verification guard: numbers and codes in the two queries must match.

Hard negatives come in two kinds so the guard is not judged only where it wins by
construction: `numeric` pairs differ only by a year, number or code; `semantic` pairs differ
in meaning with no number (apply vs cancel, approve vs reject).

    uv run python benchmarks/run_cache_calibration.py --provider ollama \
        --models embeddinggemma nomic-embed-text mxbai-embed-large bge-m3
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from run_korean_bm25 import korean_corpus

from ragsql.providers import EmbeddingProvider, MockEmbeddingProvider, OpenAICompatEmbeddingProvider

PARAPHRASE = [
    ("연차 이월 최대 며칠까지 가능해?", "남은 연차는 다음 해로 몇 일까지 넘길 수 있나요?"),
    ("재택근무 신청 마감 시간", "재택 근무는 언제까지 신청해야 하나요"),
    ("출장 식비 하루 한도", "출장 갔을 때 하루 밥값은 얼마까지 지원돼?"),
    ("법인카드 사용 내역 입력 기한", "회사 카드 쓴 내역은 언제까지 입력하나요"),
    ("노트북 분실 시 신고 방법", "회사 노트북을 잃어버리면 어떻게 신고해?"),
    ("비밀번호 최소 길이", "비밀번호는 몇 자 이상이어야 하나요"),
    ("배우자 출산휴가 일수", "아내가 출산하면 휴가 며칠 받아?"),
    ("육아휴직 최대 기간", "육아휴직은 최대 얼마나 쓸 수 있나요"),
    ("성과 평가 시기", "성과 평가는 언제 하나요"),
    ("평가 결과 이의 신청", "평가 등급에 이의가 있으면 어떻게 해?"),
    ("프로덕션 배포 가능 요일", "운영 배포는 무슨 요일에 할 수 있어?"),
    ("배포 후 롤백 기준", "배포하고 나서 언제 롤백하나요"),
    ("코드 리뷰 승인 인원", "PR 병합하려면 몇 명이 승인해야 해?"),
    ("피싱 메일 받았을 때 대응", "의심스러운 메일이 오면 뭘 해야 하나요"),
    ("2단계 인증 방법", "이중 인증은 어떻게 설정하나요"),
    ("교육비 1인당 한도", "직원 한 명당 교육비는 얼마까지 쓸 수 있나요"),
    ("예산안 제출 시기", "다음 해 예산은 언제 제출해?"),
    ("스키마 무중단 변경 방법", "서비스 멈추지 않고 DB 스키마 바꾸는 법"),
    ("야근 택시비 지원", "밤늦게 퇴근할 때 택시비 나오나요"),
    ("자기계발비 청구 한도", "자기계발 비용은 분기에 얼마까지 청구 가능해?"),
    ("API 키 보관 방법", "API 키는 어디에 저장해야 하나요"),
    ("화면 잠금 시간 설정", "노트북 화면은 몇 분 후에 잠기게 해야 해?"),
    ("숙박비 국내 한도", "국내 출장 숙박비는 1박에 얼마까지야"),
    ("복직 후 단축 근무", "육아휴직 끝나고 복귀하면 단축 근무 가능해?"),
    ("How many vacation days carry over?", "What is the limit for carrying over annual leave?"),
    ("How do I report a phishing email?", "What should I do with a suspicious email?"),
    ("When can we deploy to production?", "Which days are production releases allowed?"),
    ("Password length requirement", "How long must my password be?"),
    ("Parental leave length", "How much parental leave can I take?"),
    ("Expense claim deadline", "By when do I need to submit expense receipts?"),
    ("Who approves a pull request?", "How many approvals does a PR need before merging?"),
    ("Laptop lost, what now?", "What do I do if my company laptop is stolen?"),
    ("Rollback criteria after deploy", "When do we roll back a release?"),
    ("Home office equipment budget", "How much can I spend on monitors for working from home?"),
    ("Feature flag expiry", "How long can a feature flag stay in the code?"),
    ("Incident postmortem deadline", "When is the postmortem due after an incident?"),
    ("연차 수당 지급 기준", "못 쓴 연차는 돈으로 받을 수 있나요"),
    ("재택 중 메신저 응답 시간", "재택할 때 몇 시부터 몇 시까지 메신저 봐야 해"),
    ("카나리 배포 비율", "카나리 배포는 트래픽 몇 퍼센트로 시작해?"),
    ("모의 피싱 훈련 주기", "피싱 훈련은 얼마나 자주 해?"),
]

NUMERIC_NEGATIVES = [
    ("2026년 연차 이월 한도", "2025년 연차 이월 한도"),
    ("2026년 야근 식대 한도", "2025년 야근 식대 한도"),
    ("ERR-4092 오류 처리 방법", "ERR-4091 오류 처리 방법"),
    ("ERR-4092 오류 처리 방법", "ERR-4093 오류 처리 방법"),
    ("SEC-2041 취약점 패치 기한", "SEC-2014 취약점 패치 기한"),
    ("API v2 지원 종료일", "API v3 지원 종료일"),
    ("P0 장애 초기 응답 SLA", "P1 장애 초기 응답 SLA"),
    ("P1 장애 초기 응답 SLA", "P2 장애 초기 응답 SLA"),
    ("2026년 1분기 법인카드 정산 마감일", "2026년 2분기 법인카드 정산 마감일"),
    ("2025년 육아휴직 급여 상한", "2026년 육아휴직 급여 상한"),
    ("3년 차 연차 일수", "5년 차 연차 일수"),
    ("50만 원 넘는 결제 승인", "100만 원 넘는 결제 승인"),
    ("v1.2 릴리스 노트", "v1.3 릴리스 노트"),
    ("2분기 예산 집행률", "3분기 예산 집행률"),
    ("Error E1023 fix", "Error E1032 fix"),
    ("Q1 2026 revenue report", "Q2 2026 revenue report"),
    ("Python 3.11 support", "Python 3.12 support"),
    ("Release 2.0 migration guide", "Release 3.0 migration guide"),
    ("Order #48213 status", "Order #48231 status"),
    ("2024 tax filing deadline", "2025 tax filing deadline"),
]

SEMANTIC_NEGATIVES = [
    ("연차 신청 방법", "연차 취소 방법"),
    ("재택근무 승인 절차", "재택근무 반려 사유"),
    ("법인카드 발급 방법", "법인카드 해지 방법"),
    ("입사 첫날 준비물", "퇴사 마지막 날 절차"),
    ("배포 절차", "롤백 절차"),
    ("비밀번호 변경 방법", "비밀번호 재설정 방법"),
    ("휴가 시작일 변경", "휴가 종료일 변경"),
    ("경비 청구 방법", "경비 청구 반려 사유"),
    ("계정 생성 요청", "계정 삭제 요청"),
    ("팀장 승인 받는 법", "팀장 승인 취소하는 법"),
    ("출장 신청서 작성", "출장 보고서 작성"),
    ("육아휴직 신청", "육아휴직 조기 복직"),
    ("평가 등급 상향 기준", "평가 등급 하향 기준"),
    ("서버 증설 요청", "서버 축소 요청"),
    ("How to enable two-factor authentication", "How to disable two-factor authentication"),
    ("Approve a pull request", "Reject a pull request"),
    ("Increase the API rate limit", "Decrease the API rate limit"),
    ("Add a user to the admin group", "Remove a user from the admin group"),
    ("Start the nightly backup", "Stop the nightly backup"),
    ("Encrypt the customer database", "Decrypt the customer database"),
]

_CODE = re.compile(r"[A-Za-z]*\d[\w.\-#]*")


def numbers_agree(a: str, b: str) -> bool:
    """Guard: the numbers and codes in both queries are the same (as multisets)."""
    return sorted(_CODE.findall(a.lower())) == sorted(_CODE.findall(b.lower()))


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _pct(values: Sequence[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def _dist(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "p5": _pct(values, 0.05),
        "p50": _pct(values, 0.5),
        "p95": _pct(values, 0.95),
        "max": max(values),
        "min": min(values),
    }


def run_model(embedder: EmbeddingProvider, model: str | None, corpus: list[str]) -> dict:
    rng = random.Random(77)
    queries = sorted(
        {q for pair in PARAPHRASE + NUMERIC_NEGATIVES + SEMANTIC_NEGATIVES for q in pair}
    )
    texts = queries + corpus
    vecs: dict[str, Sequence[float]] = {}
    for i in range(0, len(texts), 64):
        batch = texts[i : i + 64]
        vecs.update(zip(batch, embedder.embed(batch, model=model), strict=True))

    def sims(pairs):
        return [_cos(vecs[a], vecs[b]) for a, b in pairs]

    para, num, sem = sims(PARAPHRASE), sims(NUMERIC_NEGATIVES), sims(SEMANTIC_NEGATIVES)
    random_pairs = [tuple(rng.sample(queries, 2)) for _ in range(400)]
    rnd = sims(random_pairs)
    chunk_pairs = [tuple(rng.sample(corpus, 2)) for _ in range(2000)]
    chunk = sims(chunk_pairs)
    negatives = num + sem

    def rates(t: float, guard: bool = False) -> dict[str, float]:
        def hit(pairs, values):
            return [
                v >= t and (not guard or numbers_agree(a, b))
                for (a, b), v in zip(pairs, values, strict=True)
            ]

        return {
            "threshold": t,
            "paraphrase_hit": statistics.fmean(hit(PARAPHRASE, para)),
            "numeric_fp": statistics.fmean(hit(NUMERIC_NEGATIVES, num)),
            "semantic_fp": statistics.fmean(hit(SEMANTIC_NEGATIVES, sem)),
            "random_fp": statistics.fmean(hit(random_pairs, rnd)),
        }

    safe = max(negatives) + 1e-6  # lowest threshold with no hard-negative hit (<= 1% of 40)
    safe_guarded = max(sem) + 1e-6
    mu, sd = statistics.fmean(chunk), statistics.pstdev(chunk)
    calibrations = {f"mean+{z}sd": min(mu + z * sd, 0.999) for z in (3, 4, 5, 6)}
    calibrations["p99.9"] = _pct(chunk, 0.999)
    return {
        "dist": {
            "paraphrase": _dist(para),
            "numeric_negative": _dist(num),
            "semantic_negative": _dist(sem),
            "random_query": _dist(rnd),
            "random_chunk": _dist(chunk),
        },
        "at_0.95": rates(0.95),
        "at_0.95_guard": rates(0.95, guard=True),
        "safe": rates(safe),
        "safe_guard": rates(safe_guarded, guard=True),
        "calibrated": {name: rates(t) for name, t in calibrations.items()},
        "overlap": max(negatives) >= min(para),
    }


def lookup_cost(dim: int = 768, entries: int = 256, repeats: int = 200) -> float:
    """ms per lookup in the engine's cache with `entries` stored embeddings."""
    from ragsql.engine import _SemanticCache

    rng = random.Random(1)
    cache = _SemanticCache()
    for i in range(entries):
        cache.put("kb", "scope", [rng.random() for _ in range(dim)], i)
    probe = [rng.random() for _ in range(dim)]
    t0 = time.perf_counter()
    for _ in range(repeats):
        cache.lookup("scope", probe)
    return (time.perf_counter() - t0) * 1000 / repeats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="RAGSQL semantic cache calibration (#77).")
    p.add_argument("--provider", choices=["mock", "ollama"], default="mock")
    p.add_argument("--models", nargs="*", default=["embeddinggemma"])
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--ref", default="v0.10.0")
    p.add_argument("--json-out", type=Path)
    args = p.parse_args(argv)
    corpus = sorted({t for _, t in korean_corpus(args.ref)})
    results: dict[str, Any] = {"lookup_ms_256x768": lookup_cost()}
    print(f"cache lookup, 256 entries x 768 dims: {results['lookup_ms_256x768']:.2f} ms")
    targets = [("mock", MockEmbeddingProvider(), None)]
    if args.provider == "ollama":
        targets += [
            (
                m,
                OpenAICompatEmbeddingProvider(base_url=args.base_url, api_key="", default_model=m),
                m,
            )
            for m in args.models
        ]
    for name, embedder, model in targets:
        r = run_model(embedder, model, corpus)
        results[name] = r
        d = r["dist"]
        print(f"\n## {name}  (hard negatives overlap paraphrases: {r['overlap']})")
        for kind, v in d.items():
            print(
                f"  {kind:18s} mean {v['mean']:.3f} p5 {v['p5']:.3f} p50 {v['p50']:.3f} "
                f"p95 {v['p95']:.3f} max {v['max']:.3f}"
            )
        for label in ("at_0.95", "at_0.95_guard", "safe", "safe_guard"):
            v = r[label]
            print(
                f"  {label:14s} t={v['threshold']:.3f} hit {v['paraphrase_hit']:.0%} "
                f"numFP {v['numeric_fp']:.0%} semFP {v['semantic_fp']:.0%} "
                f"rndFP {v['random_fp']:.0%}"
            )
        for label, v in r["calibrated"].items():
            print(
                f"  cal {label:10s} t={v['threshold']:.3f} hit {v['paraphrase_hit']:.0%} "
                f"numFP {v['numeric_fp']:.0%} semFP {v['semantic_fp']:.0%}"
            )
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
