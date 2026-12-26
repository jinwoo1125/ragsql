[English](README.md) | **한국어**

# RAGSQL

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **RAG 접착 코드를 그만 짜세요.** 별도 DB 서버 없이 내장 DuckDB 위에서 로컬 폴더·PDF·오피스 문서·CSV를 선언형 SQL로 검색합니다 — 하이브리드 검색(Vector + BM25), 리랭킹, 출처 인용, `EXPLAIN ANALYZE`, 로컬 MCP 서버까지 한 번에.

![RAGSQL 데모](assets/demo.gif)

---

## Claude · Cursor 3분 연동 (MCP)

로컬 폴더(노트, 문서, 코드)를 색인하고 Claude Code, Claude Desktop, Cursor, Antigravity에 stdio MCP 서버로 바로 연결할 수 있습니다.

```bash
# Cursor / Claude Desktop용 JSON 설정 출력 (~128 MB 다국어 'fast' 프리셋 사용):
uvx --from "ragsql[mcp,local]" ragsql mcp-config --watch ./notes --embed-model fast

# Claude Code에 바로 등록:
claude mcp add ragsql -- uvx --from "ragsql[mcp,local]" ragsql mcp --watch ./notes --db ./notes.duckdb --provider local --embed-model fast
```

터미널에서 1분 만에 직접 체험해 보려면:

```bash
pip install "ragsql[local]"
ragsql demo --provider local --embed-model fast   # ~128 MB 다국어 경량 모델 (기본값은 ~1.2 GB)
```

---

## 기존 도구와 무엇이 다른가?

| | RAGSQL | 벡터 DB (Chroma / Qdrant) | RAG 프레임워크 (LlamaIndex / LangChain) |
| :--- | :--- | :--- | :--- |
| **설치/운영** | 내장 DuckDB (`:memory:` 또는 단일 파일), 서버 불필요 | 내장 또는 별도 서버/컨테이너 | Python 코드 + 외부 벡터 스토어 |
| **질의 · 디버깅** | 선언형 SQL + `EXPLAIN ANALYZE` + 로컬 UI (`ragsql ui`) | SDK/REST 호출, 플래너 가시성 제한적 | 명령형 접착 코드, 별도 트레이싱 필요 |
| **하이브리드 · 필터 · Top-N** | `HYBRID MATCH` (Weighted/RRF), `NOT SIMILAR TO`, `PER col TOP n`, `EXPAND WINDOW` | 엔진마다 다름, 후처리 직접 구현 필요 | 리트리버·리랭커·필터를 직접 조합해야 함 |
| **폴더 동기화** | 내장 `INGEST ... SYNC` (변경 청크만 재임베딩 + `.gitignore`) | 청킹·변경 감지 직접 구현 | 별도 로더 + 인제스트 파이프라인 |
| **MCP · 웹 UI** | `ragsql mcp --watch DIR`, `ragsql mcp-config`, `ragsql ui` 기본 포함 | 별도 연동 필요 | 별도 패키지/서버 필요 |

---

## RAGSQL이란?

관계형 데이터베이스가 빠르고 다루기 쉬운 이유는, 개발자는 SQL로 *무엇을* 원하는지만 선언하고 **쿼리 옵티마이저**가 *어떻게* 효율적으로 실행할지를 결정하기 때문입니다. 반면 대부분의 RAG(Retrieval-Augmented Generation) 파이프라인은 명령형 접착 코드로 작성되어, 쿼리 플래너도 자동 최적화도 없고 관측성도 떨어집니다.

**RAGSQL**은 선언형 SQL과 규칙 기반 쿼리 옵티마이저를 로컬 RAG 워크플로에 가져옵니다.

- **RAG를 위한 하나의 선언형 언어**: 문서 적재와 동기화(`INGEST ... SYNC`), 메타데이터 필터(`IS NULL`, `LIKE`, `NOT` 등), 하이브리드 검색(`SIMILAR TO`, `KEYWORD MATCH`, 가중합 또는 RRF 결합의 `HYBRID MATCH`), 리랭킹(`RERANK TOP K`), 컨텍스트 확장(`EXPAND WINDOW`), 삭제(`DELETE FROM`), LLM 생성(`ASK ... WITH CITATIONS`), 프로파일링(`EXPLAIN ANALYZE`)을 깔끔한 SQL 문법으로 표현합니다. [SQL 한눈에 보기](#sql-한눈에-보기)를 참고하세요.
- **내장 규칙 기반 쿼리 옵티마이저 (`optimize=True/False`)**:
  1. **메타데이터 Pre-Filter Pushdown**: 벡터/BM25 점수 계산 *전에* 메타데이터 필터를 DuckDB로 내려보냅니다(`prefilter` vs `postfilter`). 두 모드는 같은 행과 점수를 반환하며, 필터가 실행되는 위치만 다릅니다.
  2. **시맨틱 캐시 조회**: `SIMILAR TO`와 `ASK`는 코사인 유사도가 0.99 이상이고 숫자·코드 토큰이 순서대로 일치할 때 캐시 결과를 재사용합니다. `Engine(semantic_cache_threshold=...)`로 유사도 임계값을 조정할 수 있습니다. `KEYWORD MATCH`와 `HYBRID MATCH`는 검색어가 정확히 같을 때만(대소문자·공백 정규화 후) 캐시가 적중합니다. 임베딩이 거의 같아도 키워드는 다를 수 있기 때문입니다(예: `2025`와 `2026`). 캐시는 LRU로 256개까지 유지되며 `INGEST` / `DELETE` / `DROP` 시 자동으로 무효화됩니다.
  3. **적응형 리랭킹**: 1위 후보가 2위보다 상대 격차 15% 이상(`(s1 - s2) / s1 >= 0.15`) 앞서면 리랭킹을 생략할 수 있습니다. 기본으로 켜지는 경우는 mock 리랭커입니다. 실제 리랭커에서 켜려면 `--adaptive-rerank` 또는 `Engine(adaptive_rerank=True)`를 지정하세요.
  4. **후보군 가지치기**: `LIMIT`이 생략되면 1차 후보 추출 개수(`max(top_k * 4, 20)`)를 자동으로 정합니다.
- **서버 설정 불필요**: **DuckDB**(`:memory:` 또는 로컬 `.duckdb` 파일 하나) 위에서 내장 실행되며, 즉시 테스트할 수 있는 결정적 오프라인 Mock 프로바이더와 실제 모델용 의존성 없는 OpenAI/Ollama 호환 HTTP 프로바이더를 제공합니다.
- **다국어 토큰화**: Unicode + 한글 바이그램 BM25와 feature hashing이 영어와 한국어 코퍼스 모두에서 잘 동작합니다. 어미·조사가 다른 한국어 질의 103개에서 BM25만으로 MRR@5 0.88, 하이브리드 검색으로 Recall@3 0.95가 나왔고, 어간 추출과 n-gram 변형은 이보다 의미 있게 낫지 않았습니다(최대 +0.02 MRR, 오차 범위; #73, `benchmarks/run_korean_bm25.py`). 알려진 한계는 조사가 붙은 2글자 단어(`집에`)가 어간(`집`)과 맞지 않는다는 점입니다.

> **리랭커**: 기본 리랭커는 오프라인 어휘 기반 `MockRerankerProvider`이며 `RERANK BY '<model>'`의 모델 이름은 사용하지 않습니다. 실제 리랭킹에는 `--reranker cohere|jina`나 자체 호스팅 `/rerank` 서버를 쓰거나([실제 리랭커 연결](#실제-리랭커-연결-cohere-jina-자체-호스팅) 참고), 직접 만든 `RerankerProvider`를 연결하세요([직접 만든 리랭커 연결](#직접-만든-리랭커-연결) 참고).

---

## 아키텍처

```text
[RAGSQL Query]
      │
      ▼
1. Parser (Lark LALR(1) EBNF → Immutable AST)
      │
      ▼
2. Planner & Rule-Based Optimizer (optimize=True / False)
   ├── Metadata Pre-Filter Pushdown
   ├── Semantic Cache Lookup
   ├── Candidate Pruning
   └── Adaptive Reranking
      │
      ├──► StorageBackend (DuckDB: Metadata Filter + Cosine Vector + BM25 + Hybrid)
      └──► AI Providers (Offline Mock / OpenAI / Local Ollama via `/v1`)
      │
      ▼
3. Structured Result (QueryResult / AskResult + Citations / EXPLAIN ANALYZE Report)
```

---

## 설치

```bash
pip install ragsql
# MCP 서버 포함:
pip install "ragsql[mcp]"
# PDF 적재 포함 (선택 문서 파서를 모두 받으려면 "ragsql[docs]"):
pip install "ragsql[pdf]"
# 서버·API 키 없이 프로세스 안에서 임베딩:
pip install "ragsql[local]"
```

`ragsql --version` 또는 `ragsql -V`로 설치된 버전을 확인할 수 있습니다.

예제·벤치마크를 실행하거나 기여하려면 소스에서 설치하세요.

```bash
git clone https://github.com/jinwoo1125/ragsql.git
cd ragsql
uv sync                  # 기본
uv sync --extra mcp      # 기본 + MCP 서버
```

## 빠른 시작 (1분)

`pip install` 뒤에 `ragsql demo`를 실행하면, 패키지에 들어 있는 작은 사내 규정 문서(18개, 한국어·영어)를 적재하고 키워드 검색과 의미 검색 비교, `EXPLAIN ANALYZE` 아래의 필터 + 하이브리드 검색, 출처가 달린 `ASK`를 차례로 보여 줍니다.

```bash
pip install "ragsql[local]"   # 프로세스 안에서 실제 의미 검색. 첫 실행 때 약 1.2 GB 다운로드
ragsql demo                   # 모델이 캐시된 뒤에는 약 1초
```

`local` extra가 없으면 `ragsql demo`는 오프라인 mock 임베딩으로 실행되고, 실제 임베딩을 쓰는 방법을 안내합니다. `--provider`로 다른 임베딩을 고를 수 있고, `--db`를 주면 데모 컬렉션을 파일에 남깁니다.

소스 checkout에서는:

```bash
# 엔드투엔드 데모 스크립트 실행 (API 키 없이 완전히 오프라인으로 동작)
uv run ragsql -f examples/demo.sql

# 대화형 SQL 셸 실행
uv run ragsql
```

### Python API

저장소 루트에서 실행하세요(`INGEST` 경로는 작업 디렉터리를 기준으로 해석됩니다).

```python
from ragsql import Engine

engine = Engine()  # Embedded DuckDB (:memory:) + offline deterministic Mock providers

engine.execute("""
    INGEST FROM 'examples/sample_docs/*.md'
    INTO knowledge_base
    CHUNK BY (size = 300, overlap = 40)
    WITH METADATA (category = 'policy', year = 2026);
""")

result = engine.execute("""
    ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
    WITH CONTEXT (
        SELECT chunk_id, content, source
        FROM knowledge_base
        WHERE category = 'policy'
          AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
        LIMIT 10
        RERANK TOP 2
    )
    WITH CITATIONS;
""")

print(result.answer)
for c in result.citations:
    print(c.chunk_id, c.source, round(c.score, 4))
```

출력 (Mock LLM은 가장 관련 있는 컨텍스트 청크를 그대로 돌려줍니다):

```text
[Mock Answer] # 연차 및 휴가 규정 (가상 샘플 문서)
dc3709923960_0000 examples/sample_docs/hr_leave.md 1.0
8800f9e44f40_0000 examples/sample_docs/expense.md 0.1665
```

### 표 형식 데이터 적재

SQL `INGEST`에 `text_col`을 지정하면 CSV와 Parquet을 행 단위로 읽습니다.
`metadata_cols`로 열을 고를 수 있으며, 생략하면 텍스트와 ID를 제외한 열이 메타데이터가 됩니다.

```sql
INGEST FROM 'reports/*.parquet' INTO reports
WITH (text_col = 'body', id_col = 'report_id', metadata_cols = 'team,year')
SYNC;
```

Python의 `engine.ingest_table("reports.csv", "reports", text_col="body")`도
Parquet 경로와 glob을 받습니다. DataFrame 예제에는 각각 `pandas` 또는
`polars pyarrow`를 설치하세요.

```python
import pandas as pd

from ragsql import Engine

engine = Engine()
rows = pd.DataFrame({"id": ["p1"], "body": ["출장비 규정"], "team": ["finance"]})
engine.ingest_dataframe(rows, "reports", source="policies", text_col="body", id_col="id")
```

```python
import polars as pl

from ragsql import Engine

engine = Engine()
rows = pl.DataFrame({"id": ["p1"], "body": ["출장비 규정"], "team": ["finance"]})
engine.register_dataframe("policies", rows)
engine.execute(
    "INGEST FROM 'policies' INTO reports WITH (format = 'dataframe', text_col = 'body', id_col = 'id')"
)
```

같은 출처 이름과 행 ID로 다시 적재하면 그 행이 갱신됩니다. ID를 지정하지 않으면
0부터 행 번호를 씁니다. `SYNC` 또는 Python의 `sync=True`는 지정한 출처에서
사라진 행을 정리합니다. 짧은 셀은 청크 하나가 되고, 긴 셀은 `CHUNK BY`로 나뉩니다.

### 테이블 조인과 다중 컬렉션 검색

RAGSQL을 열기 전에 같은 DuckDB 파일에 일반 테이블을 만듭니다.
예를 들어 `acl(source VARCHAR, principal VARCHAR, label VARCHAR)`을 만들고,
컬렉션의 출처 경로와 접근을 허용할 사용자 이름을 넣습니다.

```sql
SELECT kb.source, content, acl.label
FROM kb JOIN acl ON kb.source = acl.source
WHERE acl.principal = 'alice' AND content SIMILAR TO '출장비'
LIMIT 5;

SELECT source, content, SCORE() FROM manuals, tickets
WHERE content HYBRID MATCH '출장비' LIMIT 5;
```

첫 쿼리는 접근을 허용한 청크만 점수를 계산하고, 상위 결과에 `acl.label`을 붙입니다.
둘째 쿼리는 컬렉션별 순위를 RRF로 병합합니다. 벡터와 하이브리드 검색은 모든
컬렉션의 임베딩 모델과 차원이 같아야 합니다. [언어 명세](docs/spec.md)에 조인과 병합 규칙이 있습니다.

### 시맨틱 배제

```sql
SELECT source, SCORE() FROM kb
WHERE content SIMILAR TO '비동기 Python API'
  AND content NOT SIMILAR TO '장고 Celery 작업 큐'
LIMIT 10;
```

`SIMILAR TO`에 배제어 하나를 `AND`로 결합합니다. 긍정 질의와 배제어에 대한 코사인 유사도의 차이가 `delta`를 초과하는 청크만 남기고 긍정 점수로 정렬합니다. 기본값은 `0.0`이며, 배제어 뒤에 `(delta = 0.05)`를 적으면 마진을 높일 수 있습니다. 인덱스에서 후보가 부족하면 정확 스캔을 사용합니다. `EXPLAIN ANALYZE`는 실제 검색 경로를, Python의 `debug=True`는 배제 점수와 마진을 함께 보여 줍니다.

### ASK 무응답 게이트

```sql
ASK '노트북을 분실하면 어디에 신고하나요?'
WITH CONTEXT (
    SELECT content FROM kb WHERE content SIMILAR TO '노트북 분실 신고' LIMIT 10
)
ABSTAIN BELOW 0.6 WITH CITATIONS;
```

`0.6`은 예시입니다. 사용하는 임베딩 모델과 컬렉션에 맞춰 임계값을 보정하세요. 게이트는 리랭킹 전 검색 후보의 최고 코사인을 확인합니다. 컨텍스트가 비었거나 점수가 임계값 미만이면 리랭킹과 LLM 호출을 건너뛰고 인용 없이 무응답 메시지를 반환합니다. 점수가 임계값과 같으면 통과합니다. 게이트를 켠 요청은 시맨틱 캐시를 우회합니다. HNSW 인덱스를 쓰면 검색된 후보 안에서 최고 점수를 구합니다.

Python에서는 SQL 절을 지정하거나, SQL 절을 생략하고 `engine.execute(ask_sql, abstain_below=0.6)`을 호출합니다. 결과에서 `abstained`, `context_confidence`, `abstain_below`를 확인할 수 있습니다. `EXPLAIN ANALYZE`에는 `AskAbstentionGate` 단계로 결정이 표시됩니다.

### 비동기 실행

`AsyncEngine`에는 `Engine`과 같은 생성 옵션이나 기존 엔진을 넘길 수 있습니다.
비동기 컨텍스트 매니저가 블록 종료 시 DuckDB 연결을 닫습니다.

```python
import asyncio
from ragsql import AsyncEngine


async def main():
    async with AsyncEngine() as engine:
        await engine.execute("INGEST FROM 'examples/sample_docs/*.md' INTO kb")
        result = await engine.execute(
            "SELECT source, content FROM kb WHERE content KEYWORD MATCH '연차 이월' LIMIT 3"
        )
        print(result.rows)


asyncio.run(main())
```

SQL 실행, 표 데이터와 DataFrame 적재, DataFrame 등록, 캐시 정리를 지원합니다.
작업은 스레드에서 실행되며 같은 엔진의 작업은 순서대로 처리됩니다. 대기를
취소해도 이미 시작된 동기 작업은 완료될 때까지 잠금을 유지합니다.

### LangChain과 LlamaIndex

`ragsql[langchain]` 또는 `ragsql[llamaindex]`를 설치하고 컬렉션을 적재한
`Engine` 또는 `AsyncEngine`을 넘깁니다. 아래 코드는 Python API 예제의
`engine`과 `knowledge_base`를 사용합니다.

```python
from ragsql.adapters.langchain import RAGSQLRetriever

retriever = RAGSQLRetriever(engine, "knowledge_base", mode="hybrid", k=5)
documents = retriever.invoke("연차 이월")
```

```python
from ragsql.adapters.llamaindex import RAGSQLRetriever

retriever = RAGSQLRetriever(engine, "knowledge_base", mode="hybrid", k=5)
nodes = retriever.retrieve("연차 이월")
```

비동기 코드에서는 `ainvoke()` 또는 `aretrieve()`를 씁니다. 두 어댑터는 청크 ID,
출처, 메타데이터와 점수를 반환하며 스칼라 동등 비교, 리랭킹, 이웃 청크 확장을
지원합니다. [LangChain 리트리버 인터페이스](https://reference.langchain.com/python/langchain-core/retrievers/BaseRetriever),
[LlamaIndex 리트리버 인터페이스](https://developers.llamaindex.ai/python/framework-api-reference/retrievers/).

### SQL 한눈에 보기

```sql
-- 파일 적재. 다시 적재한 파일은 청크가 교체되지만 바뀐 청크만 다시 임베딩하고,
-- SYNC를 붙이면 이 패턴에서 삭제됐거나 제외된 파일의 청크도 정리합니다.
INGEST FROM 'examples/sample_docs/*.md' INTO kb
  CHUNK BY (size = 300, overlap = 40)
  WITH METADATA (category = 'policy', year = 2026)
  SYNC;

-- 메타데이터 필터 + 검색 연산자 하나, 이어서 리랭크와 컨텍스트 확장.
SELECT chunk_id, source, SCORE() AS score
FROM kb
WHERE year >= 2025
  AND source NOT LIKE '%security%'
  AND (owner IS NULL OR NOT category IN ('legacy'))
  AND content HYBRID MATCH '연차 이월 최대 일수' (fusion = 'rrf')
LIMIT 10
RERANK TOP 2
EXPAND WINDOW 1;

-- 메타데이터로 청크 삭제 (여기에는 검색 연산자를 쓸 수 없습니다).
DELETE FROM kb WHERE source LIKE '%/security.md' OR year < 2024;

-- 큰 컬렉션에 근사(HNSW) 벡터 검색을 켭니다.
CREATE VECTOR INDEX ON kb;
```

| 기능 | 문법 | 설명 |
| :--- | :--- | :--- |
| 메타데이터 필터 | `=`, `!=`, `<`, `<=`, `>`, `>=`, `IN (...)`, `IS [NOT] NULL`, `[NOT] LIKE`, `AND` / `OR` / `NOT`, `( )` | 키가 없으면 `IS NULL`을 뺀 모든 필터가 거짓입니다. `LIKE`는 대소문자를 구분하고 문자열 값에만 적용됩니다: `%`는 0개 이상의 문자, `_`는 한 문자, `\`는 이스케이프. `NOT (k = 'x')`는 `k`가 없는 청크도 포함하지만 `k != 'x'`는 포함하지 않습니다. |
| 검색 | `SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH '<q>' (vector_weight = 0.7, bm25_weight = 0.3, fusion = 'weighted' \| 'rrf', rrf_k = 60)` | `SELECT`마다 긍정 검색 연산자는 하나이며 필터와 `AND`로 결합합니다. `SIMILAR TO`에는 `NOT SIMILAR TO` 하나를 붙일 수 있습니다. `fusion = 'rrf'`(Reciprocal Rank Fusion)는 min-max 정규화한 점수 대신 순위를 써서 점수 스케일의 영향을 받지 않습니다. |
| 그룹별 상위 N개 | `PER <column> TOP <n>` | `<column>`(기본 컬럼 또는 메타데이터 키) 값마다 점수가 가장 높은 최대 `n`개 청크만 남깁니다. `LIMIT`과 함께 쓰면 전체 개수를 제한하며, 정확한 윈도우 결과를 위해 항상 HNSW를 우회합니다. |
| 인접 청크 | `EXPAND WINDOW <n>` | `RERANK` 뒤에 각 결과의 본문을 같은 문서 안 앞뒤 `n`개 청크까지 넓힙니다. 범위가 겹치거나 맞닿은 결과는 하나로 합쳐지고, 가장 높은 순위와 점수를 유지합니다. |
| 청크 삭제 | `DELETE FROM <collection> [WHERE <필터>]` | `WHERE`가 없으면 모든 청크를 지우고 컬렉션은 남깁니다. 청크와 BM25 색인을 한 트랜잭션에서 지웁니다. |
| 벡터 인덱스 | `CREATE VECTOR INDEX ON <collection>`, `DROP VECTOR INDEX ON <collection>` | 직접 켤 때만 쓰는 HNSW 인덱스(DuckDB `vss`)입니다. 후보 수가 정해진 `SIMILAR TO`(`LIMIT`, 또는 `LIMIT` 없이 `RERANK`만 있을 때 옵티마이저가 정하는 후보 20개)에 쓰며, 메타데이터 필터가 있어도 됩니다. 근사 검색이라 돌려주는 행의 점수와 순서는 정확 검색과 같지만, 정확한 상위 행 중 몇 개를 놓칠 수 있습니다. 다른 검색은 그대로 정확합니다. 설정은 파일에 저장되고, 인덱스는 메모리에만 있어 파일을 다시 열면 첫 검색 때 새로 만듭니다. [벡터 인덱스](#벡터-인덱스-create-vector-index) 참고. |
| 삭제·제외 파일 정리 | `INGEST ... SYNC` | 패턴 범위에서 파일이 사라졌거나 제외 규칙에 걸린 문서의 색인을 정리합니다. 패턴에 맞는 파일이 하나도 없으면 여전히 에러이므로, 오타나 분리된 디스크 때문에 컬렉션이 비지 않습니다. `EXPLAIN INGEST ... SYNC`로 지울 문서를 미리 볼 수 있습니다. |
| 다시 적재 | `INGEST` 재실행(`SYNC` 유무 무관) | 텍스트가 바뀐 청크만 다시 임베딩하고, 바뀌지 않은 청크는 저장된 임베딩을 재사용합니다. 재사용 전에 그중 하나를 다시 임베딩해 값이 같은지 확인합니다. `--provider local`로 파일 77개(청크 1,967개)를 다시 적재하면, 바뀐 것이 없을 때 0.54초, 절반을 고쳤을 때 1.38초가 걸렸습니다. 전체를 다시 임베딩하면 34초입니다(`benchmarks/run_incremental.py`). |
| 기타 | `ASK '<q>' WITH CONTEXT (SELECT ...) [WITH CITATIONS]`, `EXPLAIN [ANALYZE] ...`, `SHOW COLLECTIONS`, `DROP COLLECTION <collection>` | |

전체 문법과 의미는 [`docs/spec.md`](https://github.com/jinwoo1125/ragsql/blob/main/docs/spec.md)에 있습니다.

### OpenAI 또는 로컬 Ollama 연결

API 키는 **절대 하드코딩하지 않습니다**. `OPENAI_API_KEY` 환경 변수로 전달하거나(공식 OpenAI 엔드포인트로만 전송됨) 로컬 Ollama 서버에 연결하세요.

```python
from ragsql import Engine
from ragsql.providers import OpenAICompatEmbeddingProvider, OpenAICompatLLMProvider

# OpenAI (reads OPENAI_API_KEY from environment)
engine = Engine(
    embedder=OpenAICompatEmbeddingProvider(default_model="text-embedding-3-small"),
    llm=OpenAICompatLLMProvider(default_model="gpt-4o-mini"),
)

# Local Ollama (no API key required)
local_engine = Engine(
    embedder=OpenAICompatEmbeddingProvider(
        base_url="http://localhost:11434/v1",
        default_model="nomic-embed-text",
    ),
    llm=OpenAICompatLLMProvider(
        base_url="http://localhost:11434/v1",
        default_model="llama3.2",
    ),
)
```

### 서버 없이 로컬 임베딩 (`ragsql[local]`)

`--provider local`은 [fastembed](https://github.com/qdrant/fastembed)(ONNX Runtime, PyTorch 없음)로 프로세스 안에서 임베딩합니다. Ollama 서버도 API 키도 필요 없습니다. `ASK`용 LLM은 오프라인 mock 그대로입니다.

로컬 extra를 설치하려면 Python 버전과 플랫폼에 맞는 ONNX Runtime wheel이 필요합니다. CI 데모는 Python 3.12를 사용합니다. Intel macOS에서는 [ONNX Runtime 1.23.2 wheel 목록](https://pypi.org/project/onnxruntime/1.23.2/#files)과 fastembed의 버전 요구사항을 확인하세요.

```bash
pip install "ragsql[local]"
ragsql --provider local -c "INGEST FROM 'docs/*.md' INTO kb; SELECT source FROM kb WHERE content SIMILAR TO '연차는 며칠까지 이월되나요' LIMIT 3;"
```

```python
from ragsql import Engine
from ragsql.providers import LocalEmbeddingProvider

engine = Engine(embedder=LocalEmbeddingProvider())  # default_model="google/embeddinggemma-300m"
```

- **기본 모델:** `google/embeddinggemma-300m`(768차원, 다국어, 2048토큰, Gemma 이용 약관). 하드 네거티브 벤치마크에서 Ollama `embeddinggemma`와 같은 점수입니다(벡터 MRR@5 0.911, mock은 0.644). 후보 비교는 [#81](https://github.com/jinwoo1125/ragsql/issues/81)에 있습니다.
- **첫 사용 때 모델을 한 번 내려받습니다**(약 1.2 GB). 위치는 `FASTEMBED_CACHE_PATH`, 없으면 사용자 캐시(`~/.cache/ragsql/models`, macOS는 `~/Library/Caches/ragsql/models`, Windows는 `%LOCALAPPDATA%\ragsql\models`)입니다. 그다음부터는 오프라인으로 동작합니다.
- **다른 모델:** fastembed 텍스트 모델이면 `--embed-model`이나 `EMBED USING '<model>'`로 고를 수 있습니다. 예: `minishlab/potion-multilingual-128M`(0.5 GB, 훨씬 빠르지만 품질은 낮음).
- **모델은 컬렉션에 기록됩니다.** `EMBED USING` 없는 `INGEST`도 모델 id를 저장하므로, 다른 모델의 벡터가 한 컬렉션에 섞이지 않습니다.

### 실제 리랭커 연결 (Cohere, Jina, 자체 호스팅)

`HTTPRerankerProvider`는 Cohere 형식의 `/rerank` 엔드포인트(Cohere v2, Jina, vLLM, Infinity)를 호출합니다. CLI와 MCP 서버에서는 호스팅 프리셋을 고르면 됩니다. API 키는 해당 환경 변수에서 읽고 그 제공자에게만 보냅니다.

```bash
COHERE_API_KEY=... ragsql --reranker cohere   # 기본 모델 rerank-v5.0-pro
JINA_API_KEY=...   ragsql --reranker jina     # 기본 모델 jina-reranker-v3.5
ragsql --reranker cohere --rerank-model rerank-v4.0-fast
```

`RERANK BY '<model>' TOP k`로 질의마다 모델을 바꿀 수 있고, `RERANK TOP k`만 쓰면 기본 모델을 씁니다. localhost에서 자체 호스팅하는 서버는 키가 필요 없습니다.

```python
from ragsql import Engine
from ragsql.providers import HTTPRerankerProvider

engine = Engine(
    reranker=HTTPRerankerProvider(
        base_url="http://localhost:8000/v1", default_model="BAAI/bge-reranker-v2-m3"
    )
)
```

### 직접 만든 리랭커 연결

아래 `rerank` 메서드만 있으면 어떤 객체든 `RerankerProvider`로 쓸 수 있습니다.

```python
from ragsql import Engine


class MyReranker:  # implements ragsql.providers.RerankerProvider
    def rerank(self, query, documents, *, top_k, model=None):
        # Call your reranker here; return (document index, score) pairs, best first.
        scores = [float(len(set(query) & set(doc))) for doc in documents]
        ranked = sorted(enumerate(scores), key=lambda item: -item[1])
        return ranked[:top_k]


engine = Engine(reranker=MyReranker())
```

### 지원 파일 형식

`INGEST`는 확장자에 따라 읽는 방식을 고릅니다.

| 확장자 | 읽는 방식 |
| :--- | :--- |
| `.md`, `.txt`, 그 밖의 UTF-8 텍스트 | 슬라이딩 윈도우 청크(문단·공백 경계 우선) |
| `.html`, `.htm` | 화면에 보이는 텍스트만(`<script>`, `<style>`, `<head>` 제외), 블록 요소마다 한 줄 |
| `.jsonl` | 한 줄이 레코드 하나: `"text"` 또는 `"content"` 문자열, 없으면 JSON 전체. 레코드마다 따로 청크를 나누므로 한 청크에 두 레코드가 섞이지 않음 |
| `.pdf` | 페이지별 텍스트. `pip install "ragsql[pdf]"`(또는 `ragsql[docs]`) 필요. 메타데이터: `page`(청크가 시작하는 페이지) |
| `.docx` | 문단과 표의 텍스트. 제목(heading)에서 구역을 나눔. 메타데이터: `heading` |
| `.pptx` | 슬라이드별 텍스트를 발표 순서대로 읽고 슬라이드마다 청크를 나눔. 메타데이터: `slide` |
| `.xlsx` | 시트마다 셀을 탭으로 이은 행들로 읽고 시트마다 청크를 나눔. 메타데이터: `sheet` |
| 소스코드(`.py`, `.js`, `.ts`, `.go`, `.rs`, `.java`, `.c`, `.cpp` 등) | 최상위 블록(함수·클래스)을 통째로 `size`까지 묶음. 더 긴 블록은 주요 언어에서 안쪽 정의(메서드)에서 나누고, 그래도 길면 슬라이딩 윈도우로 분할. 메타데이터: `language`, `symbol`(청크의 첫 정의, 없으면 이어지는 정의) |

DOCX·PPTX·XLSX는 XML을 담은 zip 파일이라 표준 라이브러리만으로 읽으며, extra가 필요 없습니다. 로더 메타데이터도 다른 키처럼 필터에 쓸 수 있고(`WHERE slide = 3`, `WHERE language = 'go'`), 같은 키를 `WITH METADATA`로 주면 그 값이 우선합니다.

**구조 인식 청킹(옵트인).** 기본 청크에는 어디서 왔는지가 남지 않습니다. "연차 규정 › 이월 › 한도" 아래 청크에는 "연차"라는 말이 없을 수 있습니다. `CHUNK BY`의 두 옵션이 그 문맥을 더합니다.

```sql
INGEST FROM 'docs/**/*.md' INTO kb
  CHUNK BY (strategy = 'markdown', prefix = 'title');
```

- `strategy = 'markdown'`은 Markdown 파일을 (코드 블록 밖의) 제목에서 나눕니다. 이웃한 형제 구역은 `size`까지 묶고, 긴 구역은 윈도우로 나누며, 청크마다 `Leave policy > Carryover` 같은 `section` 메타데이터를 붙입니다. 다른 형식은 원래 로더를 씁니다.
- `prefix = 'title'`은 청크 첫 줄에 `[문서 제목]`(Markdown `#` 제목, 없으면 파일 경로)을 넣습니다. `prefix = 'path'`는 가장 구체적인 위치를 넣습니다. 제목 경로, 코드는 `파일 > 클래스 > 메서드`, Office 파일은 제목·슬라이드·시트입니다.
- 접두사는 `content`에 저장되므로 임베딩·BM25에 쓰이고 LLM에도 보입니다. 옵션을 바꾸면 그 파일을 다음에 `INGEST`할 때 다시 청킹하며, 그 전까지 기존 컬렉션은 그대로입니다.

이 저장소의 README·명세(질의 31개, `embeddinggemma-300m`, `HYBRID MATCH`)에서 `strategy = 'markdown', prefix = 'title'`은 Recall@1을 0.68에서 0.90으로 올렸고, 돌려준 글자 수는 오히려 줄었습니다. 같은 구역 이름을 쓰는 문서가 많으면 접두사 없는 제목 분할은 문서 문맥을 잃으므로 접두사와 함께 쓰세요(`benchmarks/run_chunking_eval.py`, #80).

**제외 파일.** 와일드카드 패턴은 `git`이 무시할 파일을 건너뜁니다. 작업 디렉터리 아래의 `.gitignore`와 기본 제외 목록(`.git`, `node_modules`, 가상환경, 캐시, `dist`/`build`/`target`, lock 파일, `.duckdb` 파일)을 따릅니다. 와일드카드 없이 이름을 지정한 파일은 항상 읽습니다. `INGEST ... WITH (respect_gitignore = false)`로 끌 수 있습니다. `INGEST ... SYNC`는 패턴으로 찾은 파일이 모두 제외될 때도 해당 파일의 청크를 색인에서 제거합니다. 디스크의 원본과 패턴 범위 밖의 적재 문서는 그대로 남습니다.

**읽을 수 없는 파일.** UTF-8이 아니거나, 손상된 PDF·Office 파일이거나, extra가 없거나, 크기 제한을 넘는 파일은 이유와 함께 건너뛰었다고 보고하고 나머지 파일은 적재합니다. 맞은 파일이 모두 실패하면 첫 오류로 문장이 실패합니다.

### 파일 접근 정책

기본적으로 `INGEST`는 **작업 디렉터리 안쪽** 파일만 읽습니다(MCP 서버는 서버가 실행되는 디렉터리). 절대 경로, `..`, 디렉터리 밖을 가리키는 심볼릭 링크는 거부되며, 파일 하나당 **10 MiB**로 제한됩니다. 다른 위치의 파일을 적재하려면 명시적으로 허용하세요.

```bash
uv run ragsql --allow-outside-root
```

(Python에서는 `Engine(allow_outside_root=True)`)

---

## MCP 서버 (Claude Code, Cursor, Claude Desktop, Antigravity)

RAGSQL은 로컬 **stdio MCP 서버**(`ragsql mcp`, 네트워크 포트를 열지 않음)를 제공하며, 도구는 세 가지입니다.

- `search(query, k=5, mode="hybrid"|"vector"|"keyword", filters={...}, window=0, collection=...)`: 가장 관련 있는 청크를 JSON(`chunk_id`, `source`, `score`, `content`)으로 돌려줍니다. `filters`는 메타데이터 동등 조건이고, `window`는 같은 파일의 이웃 청크를 덧붙입니다.
- `list_collections()`: 컬렉션과 청크 수를 JSON으로 돌려줍니다.
- `execute(sql)`: 모든 RAGSQL 문장을 실행합니다. 설명에 문법이 들어 있으며, 나머지 작업(`INGEST`, `EXPLAIN ANALYZE`, `ASK`, `DELETE` 등)에 씁니다.

선택 의존성 `mcp`가 필요합니다([설치](#설치) 참고). `INGEST` 경로는 서버의 작업 디렉터리를 기준으로 해석됩니다(다른 폴더를 읽으려면 `--allow-outside-root` 추가).

### 폴더를 색인하고 계속 동기화하기 (`--watch`)

명령 하나로 폴더(코드베이스, Obsidian 볼트, 메모 폴더)를 색인하고, 편집하는 동안에도 계속 검색 가능한 상태로 유지합니다.

```bash
uvx --from "ragsql[mcp,local]" ragsql mcp --watch ./notes --db ./notes.duckdb --provider local
```

- **시작할 때** 폴더 아래 색인할 수 있는 파일을 모두 `files` 컬렉션(`--collection`으로 변경)에 적재합니다. 서버가 꺼져 있는 동안 지워진 파일은 정리합니다. `--db`를 쓰면 재시작 때 바뀐 청크만 다시 임베딩하므로(#79) 빠릅니다.
- **실행 중에는** 폴더를 1초마다 훑습니다(`--poll-interval`). 새로 생기거나 고친 파일은 변경이 멈춘 뒤 다시 적재하고, 지우거나 이름을 바꾼 파일도 반영합니다. 그래서 편집 내용은 약 2초 안에 검색됩니다. 첫 동기화는 백그라운드에서 진행되므로 도구는 처음부터 응답합니다.
- **색인 대상:** 텍스트와 코드(`.md`, `.txt`, `.rst`, `.html`, `.jsonl`, `pdf` extra가 있으면 `.pdf`, `.docx`/`.pptx`/`.xlsx`, 주요 소스 파일)입니다. `.gitignore`를 따르고, 기본 제외 목록(`.git`, `node_modules`, 가상환경, 캐시, `dist`/`build`/`target`, `.obsidian`, lock 파일, `.duckdb` 파일)은 건너뜁니다.
- **오류:** 읽을 수 없는 파일은 stderr에 한 번 알리고, 파일이 바뀔 때까지 건너뜁니다. 감시는 계속됩니다.
- **임베딩**은 평소처럼 `--provider`로 고릅니다. `local`은 서버 없이 의미 검색을 하고, 기본값 `mock`은 단어만 맞추므로 시작할 때 그렇다고 알려 줍니다.
- `--watch`를 쓰면 `execute`의 `INGEST` 경로는 감시하는 폴더를 기준으로 해석되고, `search`의 기본 컬렉션은 그 폴더의 컬렉션입니다.

### Claude Code

프로젝트 폴더에서 실행하세요. Claude Code가 그 폴더에서 서버를 띄웁니다.

```bash
claude mcp add ragsql -- uvx --from "ragsql[mcp]" ragsql mcp --db ./ragsql.duckdb
```

프로젝트 폴더 자체를 색인하고 따라가게 할 수도 있습니다.

```bash
claude mcp add ragsql -- uvx --from "ragsql[mcp,local]" ragsql mcp --watch . --db ./.ragsql.duckdb --provider local
```

### Cursor (`.cursor/mcp.json`) & Claude Desktop에서 폴더 감시

`--watch`에 폴더를 직접 지정하므로 작업 디렉터리 설정이나 저장소 clone이 필요 없습니다. `/path/to/notes`를 색인할 폴더로 바꾸세요(Obsidian 볼트도 그대로 됩니다).

```json
{
  "mcpServers": {
    "ragsql": {
      "command": "uvx",
      "args": [
        "--from", "ragsql[mcp,local]",
        "ragsql", "mcp",
        "--watch", "/path/to/notes",
        "--db", "/path/to/notes/.ragsql.duckdb",
        "--provider", "local"
      ]
    }
  }
}
```

### Antigravity (`~/.gemini/config/mcp_config.json`) & Claude Desktop

이 클라이언트들은 작업 디렉터리를 지정할 수 없으므로 clone한 폴더에서 실행하고, `/path/to/ragsql`을 그 폴더 경로로 바꾸세요.

```json
{
  "mcpServers": {
    "ragsql": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/ragsql",
        "run",
        "--extra",
        "mcp",
        "ragsql",
        "mcp",
        "--db",
        "./ragsql.duckdb",
        "--provider",
        "ollama"
      ]
    }
  }
}
```

지원하는 CLI & MCP 옵션:
- `--db <path>`: 컬렉션을 로컬 `.duckdb` 파일에 저장합니다(기본값 `:memory:`).
- `--provider mock|openai|ollama|local`: 오프라인 결정적 mock(기본값), OpenAI(`OPENAI_API_KEY` 환경 변수), 로컬 Ollama(`http://localhost:11434/v1`), 프로세스 안 임베딩(`local`, `local` extra 필요) 중에서 고릅니다.
- `--watch <dir>` / `--collection <name>` / `--poll-interval <초>`: `mcp`와 함께 쓰면 폴더를 색인하고 계속 동기화합니다(위 참고).
- `--embed-model <name>` / `--llm-model <name>`: 기본 임베딩 또는 LLM 모델 이름을 바꿉니다.
- `--reranker mock|cohere|jina` / `--rerank-model <name>`: 리랭커를 고르고(기본값은 오프라인 `mock`, `cohere`/`jina`는 `COHERE_API_KEY`/`JINA_API_KEY`를 읽음) 기본 모델을 바꿉니다.
- `--allow-outside-root`: `INGEST`가 작업 디렉터리 밖의 파일을 읽도록 허용합니다(기본값 꺼짐).
- `--no-optimize`: 규칙 기반 옵티마이저를 끕니다.

---

## 웹 UI (`ragsql ui`)

검색 튜닝용 로컬 페이지입니다. 쿼리를 실행하고, 두 변형을 나란히 비교하고, `EXPLAIN ANALYZE`를 파이프라인으로 볼 수 있습니다. 표준 라이브러리와 패키지에 들어 있는 HTML 파일 하나만 쓰므로 extra 없이 오프라인으로 동작합니다.

```bash
ragsql ui --db ./kb.duckdb          # http://127.0.0.1:8765/ 을 엽니다
ragsql ui --demo                    # `ragsql demo`의 샘플 문서로 바로 써 보기
```

- **쿼리:** 결과에 출처, 점수, 내용이 나오고 쿼리 단어가 강조됩니다. 행을 누르면 점수 분해가 펼쳐집니다(벡터 점수, BM25 점수, 결합된 검색 점수, `RERANK` 전후 순위).
- **EXPLAIN ANALYZE:** 단계별 행 수와 시간, 적용된 옵티마이저 규칙, 백엔드 경로, 백엔드 SQL을 보여 줍니다.
- **비교:** 두 쿼리를 나란히 놓고 행마다 순위 변화를 표시합니다. 내장 예시로 weighted 대 RRF 결합, `EXPAND WINDOW` 유무 비교가 있습니다.
- **사이드바:** 컬렉션과 메타데이터 키, 예시, 브라우저에 저장되는 실행 기록을 보여 줍니다.
- **기본값은 안전 모드입니다.**
  - 127.0.0.1에서만 받습니다. API 호출에는 전용 헤더와 localhost `Host`가 필요하므로 다른 웹 페이지가 조작할 수 없습니다.
  - 읽기 전용입니다. `INGEST`, `DELETE`, `DROP`, 벡터 인덱스 변경은 `--allow-writes`로 시작해야 실행됩니다. 이들의 `EXPLAIN`(ANALYZE 없이)은 미리 보기일 뿐이라 허용됩니다.
- **항상 새로 실행:** 실행마다 시맨틱 캐시를 먼저 비우므로 언제나 전체 파이프라인이 보입니다.
- **옵션:** `--port`(기본 8765, `0`은 빈 포트 아무거나)와 `--no-browser`.

점수 분해는 Python에서도 쓸 수 있습니다. `engine.execute(sql, debug=True)`를 호출하면 `QueryResult.score_details`에 행마다 `ScoreDetail`이 하나씩 담깁니다. 구성 요소별 검색을 추가로 실행하므로 점검용이지, 운영 쿼리용은 아닙니다. `debug` 없이 실행하면 결과는 그대로이고 `score_details`는 `None`입니다.

---

## `EXPLAIN ANALYZE` 예시

`uv run ragsql -f examples/demo.sql` 실행 결과입니다(실행 시간은 매번 다릅니다).

```sql
EXPLAIN ANALYZE
SELECT chunk_id, source, content, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
LIMIT 10
RERANK TOP 2;
```

```text
=== EXPLAIN ANALYZE (optimizer=ON) ===
Applied Rules: metadata_prefilter_pushdown, semantic_cache_lookup, adaptive_rerank
Backend SQL:   SELECT chunk_id, doc_id, source, content, metadata, list_cosine_similarity(embedding, CAST(? AS DOUBLE[])) AS vec_score, bm25_len FROM "col_company_docs" WHERE (json_type(metadata, '$.category') IN ('VARCHAR') AND (json_extract_string(metadata, '$.category') COLLATE "binary") = ?)
Backend path:  single scan (rows=4 <= 500)
Steps:
  1. SemanticCacheLookup: MISS [0.001 ms]
  2. EmbedQuery: kind=hybrid [rows: 1->1 | 0.111 ms]
  3. BackendRetrieval: collection=company_docs, search=hybrid, filter_mode=prefilter, limit=10 [rows: 4 | 0.967 ms]
  4. AdaptiveRerank: skipped (top-1 relative gap 0.834 >= 0.15) [rows: 4->2 | 0.002 ms]
  5. Project: columns=['chunk_id', 'source', 'content', 'score'] [rows: 2->2 | 0.006 ms]
Total Time: 1.117 ms
```

이 데모는 4개 행을 한 번에 스캔합니다. 더 큰 컬렉션에서는 지연 구체화 경로를 사용해 상위 후보의 전체 행만 가져올 수 있습니다(#44).

`EXPLAIN`만 쓰면 실행하지 않고 계획만 보여 줍니다. 실행 순서는 `WHERE` → `LIMIT`(점수순 후보 추출) → `RERANK` → `EXPAND WINDOW` → `ORDER BY` → `SELECT`입니다.

```bash
uv run ragsql -c "INGEST FROM 'examples/sample_docs/*.md' INTO company_docs; EXPLAIN SELECT chunk_id, source FROM company_docs WHERE content KEYWORD MATCH '재택근무' ORDER BY source ASC LIMIT 3 RERANK TOP 2;"
```

```text
=== EXPLAIN (optimizer=ON) ===
Applied Rules: semantic_cache_lookup, adaptive_rerank
Backend SQL:   SELECT chunk_id, doc_id, source, content, metadata, bm25_len FROM "col_company_docs"
Backend path:  single scan (rows=4 <= 500)
Steps:
  1. SemanticCacheLookup: exact query match
  2. BackendRetrieval: collection=company_docs, search=keyword, filter_mode=none, limit=3
  3. AdaptiveRerank: model=default, top_k=2
  4. OrderBy: source ASC
  5. Project: Format output columns
```

---

## 벤치마크 결과

로컬에서 재현하려면:

```bash
uv run python benchmarks/run_eval.py
# 실제 임베딩, 예: 로컬 Ollama
uv run python benchmarks/run_eval.py --provider ollama --embed-model nomic-embed-text
```

옵션: `--provider mock|ollama|openai`(기본값 `mock`, 완전 오프라인), `--embed-model`, `--base-url`, `--reranker mock|cohere|jina`, `--rerank-model`, `--distractors N`(카테고리당 distractor 청크 수, 기본값 38). `RerankSkips`는 적응형 생략 횟수입니다. `run_hard_eval.py`는 옵티마이저 비교에서 적응형 생략을 명시적으로 켭니다.

5개 카테고리, 200개 청크의 합성 코퍼스에서 측정했습니다(평가 질의 10개, 내장 DuckDB, 오프라인 Mock 프로바이더). 지연 시간은 한 기기에서 한 번 실행한 값이며 실행마다 달라집니다. 패스당 질의가 10개라 p95는 사실상 가장 느린 질의의 값입니다.

### 1. 검색 전략 비교 (Top-3, `optimizer=OFF`)

| Strategy | Recall@3 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: |
| Vector Only (`SIMILAR TO`) | 1.00 | 1.00 | 0.92 ms |
| Vector Only + `CREATE VECTOR INDEX` | 1.00 | 1.00 | 1.24 ms |
| BM25 Only (`KEYWORD MATCH`) | 1.00 | 1.00 | 0.87 ms |
| Hybrid (0.6 Vec + 0.4 BM25) | 1.00 | 1.00 | 1.20 ms |
| Hybrid + Rerank (`TOP 3`) | 1.00 | 1.00 | 1.31 ms |

### 2a. 콜드 질의: 옵티마이저 OFF vs ON (메타데이터 필터 + Hybrid + Rerank, 두 모드 모두 `LIMIT 20`)

각 모드가 자기 전용 새 엔진에서 서로 다른 질의 10개를 한 번씩만 실행하므로 시맨틱 캐시는 적중하지 않습니다(실행 중 캐시 적중 0건을 assert로 확인). 두 모드가 같은 20개 후보를 리랭크하므로, 차이는 prefilter pushdown과 적응형 리랭킹뿐입니다.

| Mode | Recall@3 | MRR | Avg Latency | p95 Latency | Cache Hits | Adaptive Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimizer OFF** | 1.00 | 1.00 | 1.21 ms | 1.29 ms | 0 | 0 |
| **Optimizer ON** | 1.00 | 1.00 | **1.11 ms** | 1.21 ms | 0 | 10 |

### 2b. 반복 워크로드(웜): 옵티마이저 ON, 같은 질의 10개를 두 번

| Pass | Recall@3 | MRR | Avg Latency | p95 Latency | Cache Hits | Adaptive Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pass 1 (cold) | 1.00 | 1.00 | 1.11 ms | 1.16 ms | 0 | 10 |
| Pass 2 (warm) | 1.00 | 1.00 | **0.09 ms** | 0.10 ms | 10 | 0 |

> **결과**: 콜드 질의에서 옵티마이저는 **1.08배 빠르고**, 반복 질의는 시맨틱 캐시 덕분에 **12.71배 빠릅니다**. 200청크에서는 콜드 차이가 작습니다. 행이 적어 prefilter pushdown으로 아끼는 양이 적고, 지연 구체화(#44, #45)는 postfilter의 SQL 1회 대신 2회를 실행하기 때문입니다. 이 코퍼스에서 Recall@3과 MRR은 변하지 않았습니다. 합성 코퍼스와 mock 임베더·리랭커 기준이므로 실제 임베딩/LLM 모델에서는 Recall과 지연 시간이 다를 수 있습니다(캐시가 적중하면 원격 리랭커나 LLM 호출도 줄일 수 있습니다).

### 2c. 하드 네거티브 평가 (`run_hard_eval.py`)

`run_eval.py`는 모든 전략이 Recall@3 = 1.00으로 포화되어 전략 간 차이를 보여 주지 못합니다. `run_hard_eval.py`는 더 어려운 세트입니다. 227개 청크에 대한 질의 28개를 네 버킷으로 나눕니다(`code_year`: 연도·오류 코드만 다른 유사 문서, `paraphrase`: 키워드가 겹치지 않는 바꿔 말하기, `hard_negative`: 키워드를 잔뜩 넣은 미끼 문서, `multi_chunk`: 정답 청크 2~3개). Recall@1/3/5, MRR@5, NDCG@5로 평가하며, `run_eval.py`와 같은 `--provider` / `--reranker` 옵션에 `--json-out PATH`를 더 받습니다.

```bash
uv run python benchmarks/run_hard_eval.py
uv run python benchmarks/run_hard_eval.py --json-out hard_eval.json
```

전략 비교(필터 없음, `optimizer=OFF`), **Overall excl. paraphrase**(질의 22개):

| Strategy | R@1 | R@3 | R@5 | MRR@5 | NDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vector (`SIMILAR TO`) | 0.57 | 0.86 | 0.88 | 0.79 | 0.78 |
| BM25 (`KEYWORD MATCH`) | 0.67 | 0.86 | 0.86 | 0.86 | 0.82 |
| Hybrid (0.6/0.4) | 0.63 | 0.89 | 0.89 | 0.83 | 0.81 |
| Hybrid + Rerank (`TOP 5`) | **0.77** | 0.86 | 0.86 | **0.91** | **0.85** |

콜드 질의, 옵티마이저 OFF vs ON(카테고리 필터 + Hybrid + `RERANK TOP 5`, 두 모드 모두 `LIMIT 20`, 질의 28개 전체). 두 모드는 같은 후보와 점수를 가져오므로, 품질 차이는 모두 적응형 리랭킹이 리랭커를 건너뛴 데서 나옵니다:

| Mode | R@1 | R@3 | MRR@5 | NDCG@5 | Avg Latency | Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimizer OFF** | 0.60 | 0.75 | 0.75 | 0.71 | 1.25 ms | 0 |
| **Optimizer ON** | 0.57 | 0.75 | 0.73 | 0.70 | **1.17 ms** (1.07x) | 21 / 28 (75%) |

> **결과**: 리랭커는 Recall@1을 0.57~0.67에서 0.77로 올리며, 대부분 `hard_negative` 버킷(0.50~0.75 → 1.00)에서 나옵니다. 옵티마이저의 적응형 리랭킹은 리랭커 호출의 75%를 건너뛰고, 그 대가는 **ΔRecall@1 −0.036**(질의 1개: 키워드를 넣은 미끼 문서가 15% 격차 이상으로 1위가 되어, 고쳐 줄 리랭커가 생략됨), ΔRecall@3 0입니다. mock 프로바이더(어휘 feature hashing·겹침) 기준입니다. `paraphrase` 버킷은 의미 기반 임베더나 리랭커가 있어야 풀 수 있어 위 Overall 행에서 뺐고, `code_year`는 정확한 토큰 해싱이 `2025년`/`2026년`을 구분하므로 1.00으로 포화됩니다. 두 버킷은 실제 임베더·리랭커(`--provider ollama|openai`, `--reranker cohere|jina`) 평가용입니다.

실제 임베딩 결과: `--provider local`(기본 `google/embeddinggemma-300m`, mock 리랭커)을 mock 임베딩과 비교했습니다. 28개 쿼리 전체이고, 마지막 열은 `paraphrase` 버킷만 따로 본 값입니다.

```bash
pip install "ragsql[local]"
uv run python benchmarks/run_hard_eval.py --provider local
```

| 전략 | 임베딩 | R@1 | R@3 | MRR@5 | NDCG@5 | Paraphrase MRR@5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Vector (`SIMILAR TO`) | mock | 0.45 | 0.71 | 0.64 | 0.65 | 0.12 |
| Vector (`SIMILAR TO`) | **local** | **0.70** | **0.91** | **0.91** | **0.87** | **0.58** |
| Hybrid (0.6/0.4) | mock | 0.49 | 0.73 | 0.67 | 0.66 | 0.08 |
| Hybrid (0.6/0.4) | **local** | 0.60 | 0.86 | 0.82 | 0.79 | 0.42 |

- **Ollama와 같은 점수:** Ollama `embeddinggemma`와 같은 점수(벡터 MRR@5 0.911)이고, 서버가 필요 없습니다.
- **여기서는 하이브리드가 벡터보다 낮음:** 의미 임베딩에서는 BM25 비중이 키워드를 채워 넣은 미끼 문서를 다시 끌어올리기 때문입니다. 가중치는 mock 기준으로 맞춘 값입니다.
- **모델 선택:** 후보 모델 비교는 [#81](https://github.com/jinwoo1125/ragsql/issues/81)에 있습니다.
- **설치·다운로드 크기**(macOS arm64, Python 3.12):
  - 기본 설치는 약 51 MB이고, `ragsql[local]`을 더하면 약 207 MB입니다(ONNX Runtime, tokenizers, NumPy, PyTorch 없음).
  - 모델은 한 번만 내려받으며 약 1.2 GB입니다.
  - 쿼리 임베딩은 CPU에서 한 번에 약 6 ms입니다.

### 2d. 로컬 LLM 답변 품질 (`run_answer_eval.py`)

위 검색 표들은 어떤 청크가 돌아오는지를 잽니다. `run_answer_eval.py`는 답변 자체를 잽니다. `run_hard_eval.py`와 같은 질문 28개를 같은 227개 청크 코퍼스에서 `ASK ... WITH CONTEXT (SELECT ...)`로 묻고, 답변에 정답 사실(gold fact)이 들어 있는지 규칙으로 확인합니다(LLM 채점 없음). 질문마다 같은 문서로 여덟 가지 조건에서 답하게 하므로, RAGSQL의 효과는 추측이 아니라 조건 간 차이로 드러납니다. 검색 조건은 모두 같은 `category = ...` 필터를 씁니다.

```bash
uv run python benchmarks/run_answer_eval.py --provider ollama --embed-model embeddinggemma --llm-model qwen3:8b
```

사실 재현율(답변에서 찾은 정답 사실의 비율), 임베딩 `embeddinggemma`, mock 리랭커, 모델마다 1회 실행:

| 생성 모델 | A: 컨텍스트 없음 | B: 카테고리 전체 | C: 벡터 top 3 | D1: 키워드 | D2: 하이브리드 | D3: 하이브리드 RRF | D4: + 리랭크 | D5: + `EXPAND WINDOW 1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| llama3.2:3b | 0.02 | 0.76 | 0.82 | 0.66 | 0.75 | 0.80 | 0.71 | 0.80 |
| mistral-nemo | 0.05 | 0.79 | 0.86 | 0.70 | 0.85 | 0.84 | 0.82 | **0.89** |
| gpt-oss:20b | 0.04 | 0.85 | 0.85 | 0.77 | 0.81 | 0.85 | 0.82 | **0.90** |
| qwen3:8b | 0.03 | **0.95** | 0.90 | 0.77 | 0.88 | 0.88 | 0.86 | 0.93 |

비용과 `multi_chunk` 버킷(답이 청크 2~3개에 걸친 질문):

| 생성 모델 | 지연 B → D2 | `multi_chunk` D4 → D5 | 답할 수 없는 질문 8개에서 거절 비율 (B / D5) |
| :--- | :---: | :---: | :---: |
| llama3.2:3b | 0.66 s → 0.50 s | 0.25 → 0.65 | 0.50 / 0.50 |
| mistral-nemo | 2.0 s → 1.2 s | 0.32 → 0.65 | 0.62 / 0.50 |
| gpt-oss:20b | 5.2 s → 4.7 s | 0.50 → 0.85 | 1.00 / 0.88 |
| qwen3:8b | 10.9 s → 8.4 s | 0.50 → 0.85 | 1.00 / 1.00 |

> **결과**: 사실이 비공개 합성 코퍼스에만 있으므로, 컨텍스트가 없으면 모델은 거의 답하지 못합니다(0.02~0.05). 청크 3개를 검색해 주는 것은 카테고리 전체(B, 텍스트 17배)를 주는 것과 오차 범위 안에서 같고 더 빠릅니다. `multi_chunk` 답변을 살리는 것은 `EXPAND WINDOW 1`이며(위 모든 모델에서 +0.33~+0.40), 네 모델 중 셋에서 가장 좋은 검색 조건입니다. `KEYWORD MATCH`만 쓰는 조건이 가장 약하고(llama3.2:3b는 `paraphrase` 질문을 하나도 찾지 못함), `D2`와 `D3`는 구분되지 않습니다. "문서에 없다"고 말하는지는 모델 크기보다 모델 계열에 더 좌우되며, 거절 판정은 질문 8개에 대한 키워드 휴리스틱입니다. 질문 28개, 1회 실행이므로 약 0.05의 차이는 노이즈입니다. 로컬 모델 10개의 전체 결과는 #55에 있습니다.

### 2e. 실제 임베딩과 크로스 인코더를 사용한 점수 결합

Ollama 임베딩으로 기본 가중합(벡터 0.7 / BM25 0.3)과 RRF(`rrf_k = 60`)를 비교했습니다. 리랭크 열은 상위 후보 20개에 BGE v2 M3 크로스 인코더를 항상 실행한 결과입니다. 지표는 MRR@5입니다.

| 질의 집합 | 임베더 | 벡터 | BM25 | 가중합 | RRF | 가중합 + 리랭크 | RRF + 리랭크 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 하드 네거티브 (28) | embeddinggemma | 0.91 | 0.69 | 0.84 | 0.85 | 0.91 | 0.91 |
| 한국어 (103) | embeddinggemma | 0.69 | 0.88 | 0.87 | 0.81 | 0.96 | 0.93 |
| 문서 (31) | embeddinggemma | 0.68 | 0.67 | 0.79 | 0.76 | 0.87 | 0.87 |
| 하드 네거티브 (28) | nomic-embed-text | 0.53 | 0.69 | 0.70 | 0.63 | 0.82 | 0.82 |
| 한국어 (103) | nomic-embed-text | 0.12 | 0.88 | 0.86 | 0.44 | 0.97 | 0.92 |
| 문서 (31) | nomic-embed-text | 0.46 | 0.67 | 0.72 | 0.54 | 0.82 | 0.73 |

기본 결합 방식은 가중합을 유지합니다. RRF는 embeddinggemma의 하드 네거티브 집합에서 앞섰지만, 한국어와 문서 집합에서 뒤처졌고 특히 벡터 검색이 약할 때 격차가 컸습니다. nomic-embed-text는 현재 프로바이더와 같은 원문 입력으로 평가했습니다. 가중합 6개 실험 중 4개에서 15% 격차로 리랭크를 생략하면 항상 실행할 때보다 Recall@1이 0.04~0.07 하락했습니다. 5만 청크에서 HNSW/BM25 상위 50개의 합집합은 정확 검색 상위 10개를 99.5~100% 포함했지만 합집합 안에서 점수를 결합하면 Recall@10이 0.793~0.858이었고, 필터가 있으면 후보를 찾는 단계가 정확 하이브리드 전체 실행보다 느렸습니다. [전체 결과와 측정 방법 (#74)](https://github.com/jinwoo1125/ragsql/issues/74#issuecomment-7880041929).

### 2f. 시맨틱 캐시 임계값 실험

패러프레이즈 40쌍과 하드 네거티브 40쌍(숫자·코드 차이 20쌍, 의미 차이 20쌍)을 비교했습니다. 0.95 열은 토큰 검사 전 오탐률입니다. 측정한 네 임베더에서 모든 하드 네거티브의 유사도가 0.99 미만이었고, 두 임계값 모두 패러프레이즈 캐시 적중률은 0%였습니다.

| 임베더 | 0.95 숫자·코드 오탐률 | 0.95 의미 오탐률 | 0.99 전체 하드 네거티브 오탐률 |
| :--- | ---: | ---: | ---: |
| embeddinggemma | 5% | 0% | 0% |
| nomic-embed-text (원문 입력) | 5% | 35% | 0% |
| mxbai-embed-large | 5% | 15% | 0% |
| bge-m3 | 0% | 5% | 0% |

새 기본값은 0.99이며 숫자·코드 토큰이 일치해야 캐시가 적중합니다. 유사도 임계값을 직접 지정해도 토큰 검사는 적용됩니다. [전체 결과와 측정 방법 (#77)](https://github.com/jinwoo1125/ragsql/issues/77#issuecomment-7880042203).

### 2g. 구조 인식 청킹과 한국어 BM25

`embeddinggemma-300m`을 사용한 하이브리드 검색 결과입니다. 문서 코퍼스는 v0.10.0의 README와 SQL 명세(질의 31개)입니다. 합성 한국어 안내서(질의 100개)는 여러 정책 문서가 같은 절 제목을 공유합니다.

| 코퍼스 | 청킹 옵션 | Recall@1 | Recall@3 | MRR@5 |
| :--- | :--- | ---: | ---: | ---: |
| 문서 | 기본 크기 분할 | 0.68 | 0.90 | 0.79 |
| 문서 | Markdown + 제목 접두사 | 0.90 | 0.97 | 0.92 |
| 한국어 안내서 | 기본 크기 분할 | 0.70 | 0.80 | 0.76 |
| 한국어 안내서 | 크기 분할 + 제목 접두사 | 0.86 | 1.00 | 0.93 |

한국어 안내서에서 문서 맥락을 묻는 질의는 접두사 없이 제목에서 나누면 Recall@1이 0.00이었습니다. 구조 인식 청킹은 옵트인으로 유지합니다. 수치는 검색 품질 평가 결과입니다. [전체 결과와 측정 방법 (#80)](https://github.com/jinwoo1125/ragsql/issues/80#issuecomment-7877261751).

445개 청크를 대상으로 한국어 질의 103개를 비교한 결과, 기본 한글 바이그램 토크나이저(T0)를 유지합니다. 바이그램만 쓰는 변형은 포스팅을 17% 줄였고 키워드 MRR@5는 오차 범위인 0.02만큼 높았으며 하이브리드 점수는 같았습니다. [전체 결과와 측정 방법 (#73)](https://github.com/jinwoo1125/ragsql/issues/73#issuecomment-7877341099).

| 토크나이저 | 키워드 R@3 | 키워드 MRR@5 | 하이브리드 R@3 | 하이브리드 MRR@5 | 포스팅 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| T0 (기본값) | 0.97 | 0.88 | 0.95 | 0.87 | 23,819 |
| T2 (한글 바이그램만) | 0.98 | 0.90 | 0.95 | 0.87 | 19,754 |

### 2h. 시맨틱 배제

EmbeddingGemma 벡터 5만 건에서 배제어 하나를 적용했을 때 임베딩을 포함한 P95는 12.82ms에서 22.86ms로 늘었습니다(1.78배). 정확 배제 대비 Recall@10은 0.996이었습니다. [벤치마크 상세 결과](https://github.com/jinwoo1125/ragsql/issues/112#issuecomment-7891970220).

### 3. 규모별 벤치마크

```bash
uv run python benchmarks/run_scale.py            # 약 1분, 오프라인, mock 프로바이더
uv run python benchmarks/run_scale.py --sizes 1000,5000 --repeats 5 --no-profile
```

측정 기기: **Apple M6 (12코어), RAM 24 GB, macOS (Darwin 27.2), Python 3.12.16, DuckDB 2.0.1**, 1회 실행. 코퍼스는 `run_eval.py`의 것을 distractor 수만 늘려 사용했습니다. 각 칸은 질의 30개(평가 질의 10개 x 3회), `LIMIT 20`, `optimize=False`라 시맨틱 캐시는 적중하지 않습니다. `optimize=False`에서는 메타데이터 필터(`category = ...`, 전체의 약 1/5)가 **postfilter**로 동작해 모든 행을 가져온 뒤 Python에서 거릅니다. 마지막 열은 옵티마이저의 **prefilter** 계획을 백엔드에서 직접 실행한 값(필터가 DuckDB `WHERE`에 들어감, 파싱·질의 임베딩·캐시 제외)이라 `Engine.execute` 열과 그대로 비교할 수는 없습니다.

| Chunks | Mock embed | Upsert |
| ---: | ---: | ---: |
| 1,000 | 0.03 s | 0.20 s |
| 10,000 | 0.26 s | 1.72 s |
| 50,000 | 1.34 s | 8.94 s |

| Chunks | Search | 필터 없음 avg / p95 | Postfilter avg / p95 | 백엔드 prefilter avg / p95 |
| ---: | :--- | ---: | ---: | ---: |
| 1,000 | `SIMILAR TO` | 1.2 / 1.3 ms | 2.3 / 2.6 ms | 0.9 / 1.0 ms |
| 1,000 | `KEYWORD MATCH` | 1.1 / 1.7 ms | 2.2 / 2.5 ms | 1.1 / 1.4 ms |
| 1,000 | `HYBRID MATCH` | 1.8 / 2.4 ms | 3.0 / 3.2 ms | 1.4 / 1.6 ms |
| 10,000 | `SIMILAR TO` | 4.5 / 4.9 ms | 18.5 / 21.2 ms | 2.9 / 3.2 ms |
| 10,000 | `KEYWORD MATCH` | 4.0 / 8.1 ms | 16.7 / 19.3 ms | 2.7 / 4.0 ms |
| 10,000 | `HYBRID MATCH` | 8.7 / 12.8 ms | 21.1 / 23.7 ms | 4.5 / 5.8 ms |
| 50,000 | `SIMILAR TO` | 17.6 / 17.9 ms | 93.9 / 105.2 ms | 10.4 / 10.7 ms |
| 50,000 | `KEYWORD MATCH` | 15.6 / 37.2 ms | 89.1 / 94.7 ms | 9.3 / 13.7 ms |
| 50,000 | `HYBRID MATCH` | 38.8 / 60.7 ms | 107.2 / 149.5 ms | 17.7 / 22.4 ms |

모든 distractor에 들어 있는 단어로 질의하면(`정기 회의 일정 공유`) BM25가 컬렉션 거의 전체에 점수를 매겨야 하므로, postings 조회에는 가장 불리한 경우입니다:

| Chunks | Search | 필터 없음 avg / p95 | Postfilter avg / p95 |
| ---: | :--- | ---: | ---: |
| 1,000 | `KEYWORD MATCH` | 2.6 / 3.1 ms | 2.6 / 2.7 ms |
| 1,000 | `HYBRID MATCH` | 3.3 / 3.4 ms | 3.4 / 3.5 ms |
| 10,000 | `KEYWORD MATCH` | 16.8 / 17.2 ms | 19.7 / 22.1 ms |
| 10,000 | `HYBRID MATCH` | 21.7 / 22.1 ms | 26.1 / 38.1 ms |
| 50,000 | `KEYWORD MATCH` | 88.6 / 100.3 ms | 103.6 / 110.2 ms |
| 50,000 | `HYBRID MATCH` | 112.1 / 124.4 ms | 118.4 / 127.6 ms |

#### 벡터 인덱스 (`CREATE VECTOR INDEX`)

`CREATE VECTOR INDEX ON <collection>`(#12)은 후보 수가 정해진 `SIMILAR TO`(`LIMIT`, 또는 `LIMIT` 없이 `RERANK`만 있을 때 옵티마이저의 후보 20개)에 근사 HNSW 인덱스(DuckDB `vss` 확장, 처음 쓸 때 설치)를 켭니다.
- **동작.** HNSW 인덱스로 후보를 찾은 뒤 정확 검색과 같은 코사인으로 점수를 다시 매깁니다. 그래서 점수와 동점 순서는 같고, 어떤 행이 상위 k에 드는지만 근사입니다.
- **필터 (#61, #66).** 필터가 있는 검색도 인덱스를 씁니다. 메모리의 인덱스 테이블이 `doc_id`, `source`, `metadata`를 복사해 두므로 필터는 정확 검색과 같은 규칙으로 판정합니다. 검색마다 필터의 선택도로 세 경로 중 하나를 고릅니다. 선택도는 고정된 표본 2,000행으로 추정하고, 표본은 `INGEST`·`DELETE` 뒤에 다시 뽑습니다.
  - **과다 추출**은 기본적으로 추정 선택도가 7.5% 이상일 때 사용합니다. 필터 없는 인덱스 검색으로 후보를 약 2k / 선택도개(최대 2,000) 뽑고, 그중 필터를 통과한 상위 k개를 씁니다.
  - **정확 검색**은 기본적으로 7.5% 미만일 때 사용합니다. 메모리의 인덱스 테이블을 `FLOAT`로 훑고, k번째 점수에서 `FLOAT` 오차 범위 안에 드는 행을 모두 `DOUBLE`로 다시 점수 매깁니다. 행, 점수, 동점 순서는 `DOUBLE` 스캔과 같습니다(#72). `hnsw_float_exact_scan=False`면 `DOUBLE` 스캔을 씁니다.
  - **필터 HNSW**를 초기 경로로 쓰려면 `hnsw_filtered_min_selectivity`를 `hnsw_overfetch_min_selectivity`보다 낮게 설정합니다. 필터가 인덱스용 테이블의 열을 하나 이하로 읽을 때 DuckDB가 인덱스 검색 안에서 필터를 적용합니다(#104).
  - 과다 추출이 k개를 못 채우면 기본적으로 정확 검색으로 다시 실행합니다. 필터가 질의와 멀리 떨어진 행을 남기는 경우 재실행이 자주 필요합니다. `EXPLAIN`에는 처음 선택한 경로와 추정값이 나옵니다(예: `hnsw over-fetch (approximate, selectivity~0.200, candidates=100, rows=N)`).
- **타입 필터 열 (#70).** 메모리의 인덱스 테이블은 만들 때 가장 많은 행에 있는 메타데이터 키를 최대 16개(`hnsw_typed_filter_keys`) 골라, 각 키를 가장 흔한 JSON 타입의 열로 함께 복사합니다. 인덱스 테이블에 거는 필터는 JSON을 해석하는 대신 이 열을 비교하며, 결과는 같습니다. 값이 없거나 null이거나 다른 타입인 행은 전처럼 통과하지 못합니다. 5만 행에서 1% 필터가 15 ms에서 1.5 ms가 됐고, 필터 HNSW와 과다 추출은 30~53% 빨라졌으며, 생성 시간은 그대로였습니다. 키 하나에 행당 메모리 약 8바이트가 들고, `.duckdb` 파일에는 아무것도 쓰지 않습니다.
- **정확 검색으로 남는 경우.** `content` 필터, postfilter(`optimize=False`), `KEYWORD MATCH`, `HYBRID MATCH`, 모든 행을 읽는 검색(`LIMIT`도 `RERANK`도 없음)은 정확 경로를 그대로 씁니다.
- **저장.** DuckDB의 HNSW 영속화가 실험 기능이라 인덱스는 `.duckdb` 파일에 쓰지 않습니다. 파일을 다시 열면 첫 검색 때 메모리에 새로 만듭니다.
- **조정.** 탐색 폭은 `CostConfig(hnsw_ef_search=256)`으로 정합니다. DuckDB 기본값은 64지만, 256으로 올리면 어려운 무작위 벡터에서 recall@10이 0.70에서 0.96으로 오르고 시간은 10% 정도만 늡니다. `hnsw_overfetch_min_selectivity`와 `hnsw_filtered_min_selectivity`는 기본값이 모두 0.075이고, `hnsw_overfetch_max_candidates`는 2,000입니다. 임계값을 1보다 크게 주면 해당 경로가 초기 선택에서 제외됩니다. `hnsw_overfetch_fallback="filtered"`를 지정하면 지원되는 필터에서 정확 검색 전에 필터 HNSW를 시도합니다.

실제 임베딩: `embeddinggemma`(768차원), 설치된 Python 패키지의 docstring 청크 10,000개, 넣지 않은 청크 50개를 질의로 써서 백엔드만 측정했습니다. `benchmarks/run_vector_index.py --rows 10000`으로 같은 비교를 할 수 있습니다. 지연 시간은 다른 작업이 없을 때 잰 값이며, Ollama가 아직 바쁠 때 잰 값은 34 / 8.5 ms로 비율(약 4배)은 같았습니다.

| 행 수 | 정확 `SIMILAR TO` | HNSW | recall@10 / @20 | top-1 일치 | 인덱스 생성 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | – | – | 1.000 / 1.000 | 100% | 0.19 s |
| 10,000 | 7.0 ms | 1.7 ms | 0.997 / 0.998 | ≥ 99.6% | 0.4 s |

필터가 있는 검색(#61, #66, #68, #70, #72)은 `benchmarks/run_vector_index.py`로 쟀습니다(v0.10.0). `embeddinggemma`(768차원), docstring 청크 50,000개, 넣지 않은 질의 50개 × 3회, `LIMIT 10`, 백엔드만 측정했습니다. 인덱스 생성은 2.4초, 필터 없는 검색은 정확 검색 26.8 ms 대비 1.8 ms(recall@10 0.998)입니다. 필터는 두 종류입니다.
- **무작위**: 청크마다 `bucket = i % 100`을 넣어, `bucket < 20`은 의미와 상관없이 행의 20%를 남깁니다.
- **연관**: 각 청크를 기준 청크 5·20·100개 중 가장 비슷한 것으로 묶었습니다. "같은 군집"은 질의가 속한 군집을, "먼 군집"은 질의와 가장 덜 비슷한 군집을 남깁니다. 남는 행은 질의별 평균입니다.

각 칸은 평균 지연 / recall@10입니다. "정확"은 인덱스 없는 `DOUBLE` 스캔입니다. "자동"은 기본 설정이고 괄호 안이 고른 경로입니다. "필터 HNSW"와 "과다 추출" 열은 `CostConfig`로 한 경로를 강제한 값이고, 마지막 열은 비교용 v0.9.0 "자동"입니다.

| 필터 | 조건 | 남는 행 | 정확 | 자동 | 필터 HNSW | 과다 추출 | v0.9.0 자동 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bucket < 50` | 무작위 | 50% | 24.9 ms | 2.8 ms / 0.998 (과다 추출) | 4.1 ms / 1.000 | 2.8 ms / 0.998 | 4.5 ms |
| `bucket < 20` | 무작위 | 20% | 19.2 ms | 2.5 ms / 0.998 (과다 추출) | 4.1 ms / 1.000 | 2.5 ms / 0.998 | 4.0 ms |
| `bucket < 10` | 무작위 | 10% | 17.6 ms | 2.6 ms / 0.996 (과다 추출) | 5.0 ms / 1.000 | 2.7 ms / 0.996 | 5.0 ms |
| `bucket < 5` | 무작위 | 5% | 16.6 ms | 3.3 ms / 0.994 (과다 추출) | 6.6 ms / 1.000 | 3.0 ms / 0.994 | 6.6 ms |
| `bucket < 3` | 무작위 | 3% | 16.1 ms | 8.6 ms / 1.000 (필터 HNSW) | 8.5 ms / 1.000 | 3.3 ms / 0.996 | 14.7 ms |
| `bucket < 1` | 무작위 | 1% | 16.1 ms | **1.5 ms / 1.000 (정확)** | 13.8 ms / 1.000 | 6.1 ms / 1.000 | 16.5 ms |
| 5 군집 | 같은 군집 | 21.6% | 20.1 ms | 3.0 ms / 0.994 (과다 추출) | 4.4 ms / 1.000 | 3.1 ms / 0.994 | 4.6 ms |
| 5 군집 | 먼 군집 | 17.7% | 19.2 ms | 9.2 ms / 1.000 (과다 추출 → 필터 HNSW 재실행) | 7.7 ms / 1.000 | 9.0 ms / 1.000 | 20.5 ms |
| 20 군집 | 같은 군집 | 12.9% | 18.5 ms | 2.8 ms / 0.998 (대부분 과다 추출) | 4.0 ms / 1.000 | 2.9 ms / 0.998 | 6.1 ms |
| 20 군집 | 먼 군집 | 1.7% | 16.6 ms | 4.3 ms / 1.000 (대부분 정확) | 15.2 ms / 1.000 | 19.6 ms / 1.000 | 18.0 ms |
| 100 군집 | 같은 군집 | 1.4% | 16.3 ms | 1.9 ms / 1.000 (대부분 정확) | 5.3 ms / 0.998 | 5.7 ms / 0.998 | 15.7 ms |
| 100 군집 | 먼 군집 | 0.4% | 15.8 ms | 1.6 ms / 1.000 (대부분 정확) | 16.8 ms / 1.000 | 22.4 ms / 1.000 | 16.3 ms |

- **v0.10.0 개선.** 타입 필터 열과 DOUBLE 재채점을 사용한 정확 검색은 인덱스 없는 정확 검색의 16~18 ms에서 1.5~4.3 ms로 줄었습니다(#72, #70). 타입 필터 열 덕분에 두 인덱스 경로도 1.4~2배 빨라졌습니다. 당시의 필터 HNSW 재실행으로 위 먼 군집 필터가 20.5 ms에서 9.2 ms로 줄었습니다(#68).
- **현재 보정 결과.** 여러 열을 읽는 필터는 과다 추출 또는 정확 검색으로 처리합니다. 5만 건 재측정에서 5%까지는 무작위·가까운 군집·먼 군집 모두 정확 검색이 가장 빨랐고, 10%와 20%에서는 무작위와 가까운 군집의 과다 추출이 더 빨랐습니다. 같은 그래프에서 10% 먼 군집의 과다 추출이 모자랄 때 정확 검색으로 재실행하자 P95가 18.41 ms에서 7.14 ms로 줄었습니다. [다중 열 라우팅(#104)](https://github.com/jinwoo1125/ragsql/issues/104), [실측 결과(#69)](https://github.com/jinwoo1125/ragsql/issues/69#issuecomment-7882954934).
- **인덱스 생성은 실행마다 조금씩 달라서** recall이 ±0.005 정도 움직입니다. 필터 HNSW와 필터 없는 검색도 마찬가지입니다.

`run_scale.py`는 같은 비교를 mock 코퍼스로 출력합니다. mock 임베더의 희소 해시 벡터는 HNSW에 불리합니다. 대부분의 쌍이 코사인 0이라 그래프가 따라갈 단서가 거의 없습니다. 그래서 동점을 감안한 recall이 1k의 0.98에서 50k의 0.16까지 떨어집니다. 인덱스는 실제 임베딩과 함께 쓰세요. `run_eval.py`에서는 인덱스를 켜도 Recall@3과 MRR이 1.00으로 같습니다.

50k에서 시간이 쓰이는 곳(행마다 질의 1개를 `cProfile`로 측정, `Engine.execute` 대비 비율. 프로파일러는 C보다 Python 쪽을 부풀려 보이게 합니다):

| Search | Filter | DuckDB fetch | 결과 생성 (`_row_to_hit` + `replace`) | Postfilter | BM25 (Python) | 기타 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `SIMILAR TO` | none | 97% | <1% | – | – | 3% |
| `SIMILAR TO` | postfilter | 14% | 51% | 25% | – | 10% |
| `KEYWORD MATCH` | none | 46% | <1% | – | 13% | 41% |
| `KEYWORD MATCH` | postfilter | 13% | 53% | 26% | <1% | 8% |
| `HYBRID MATCH` | none | 56% | <1% | – | 5% | 39% |
| `HYBRID MATCH` | postfilter | 16% | 49% | 24% | <1% | 11% |

> **결과**: 지연 시간은 여전히 컬렉션 크기에 비례하지만, 질의마다 하는 일은 계속 줄고 있습니다. #26은 상위 k개 후보에 대해서만 `SearchHit`을 만들고, #28은 질의마다 모든 후보를 다시 토큰화하는 대신 upsert할 때 BM25 postings를 저장합니다(점수는 비트 단위로 동일). #43은 `SIMILAR TO`의 정렬과 `LIMIT`을 DuckDB로 내려보내고, #44(지연 구체화)는 `KEYWORD MATCH` / `HYBRID MATCH`가 `chunk_id`, 코사인 점수, 토큰 수만 스캔한 뒤 상위 k개의 전체 행만 가져오게 합니다. 둘 다 전체 스캔과 정확히 같은 행을 반환합니다. 50k 필터 없음 기준으로 `SIMILAR TO` / `KEYWORD MATCH` / `HYBRID MATCH`는 118 / 383 / 395 ms(#24)에서 33 / 33 / 48 ms(#28)를 거쳐 **18 / 16 / 39 ms**가 되었습니다(#43: `SIMILAR TO` 31 → 18 ms, #44: `KEYWORD MATCH` / `HYBRID MATCH` 32 / 47 → 16 / 39 ms). 백엔드 prefilter는 15 / 13 / 23 ms에서 10 / 9 / 18 ms로, 흔한 단어 질의는 311 / 323 ms(#24)에서 89 / 112 ms로 줄었습니다. 대신 postings를 쓰느라 upsert는 #28 이전보다 약 20% 느립니다(50k에서 7.6 s → 8.9 s). #28 이전에 만든 `.duckdb` 파일도 그대로 동작합니다. 그 컬렉션에 다음 upsert가 일어나 postings가 만들어질 때까지는 BM25를 예전처럼 다시 토큰화해서 계산합니다. 남은 병목은 세 가지입니다. `SIMILAR TO`는 이제 DuckDB 스캔과 코사인 계산이 거의 전부(50k에서 97%)이고, postfilter(`optimize=False`)는 메모리 내 조건 검사에 hit이 필요해서 여전히 모든 행의 hit을 만듭니다. 또 1k 백엔드 prefilter는 내려보낸 정렬과 추가 SQL 문장 때문에 작은 고정 비용을 냅니다(0.6 / 0.9 / 1.3 → 0.9 / 1.1 / 1.4 ms). 약 200행으로는 이 비용을 되찾지 못합니다. #59부터 DuckDB 백엔드는 컬렉션이 500행 이하면 대신 전체를 한 번에 스캔합니다(`CostConfig(single_scan_max_rows=500)`, mock 프로바이더로 잰 교차점). 결과 행은 같고, 작은 컬렉션의 백엔드 질의는 3~40% 빨라지며, 500행을 넘는 컬렉션은 이전과 똑같이 동작합니다. `EXPLAIN`은 이 선택을 `Backend path`로 보여 줍니다. 그 밖의 크기·선택도 기반 선택은 이후 통계 기반 옵티마이저에 맡깁니다.

Ollama나 다른 실제 모델로 돌려 보셨나요? [커뮤니티 벤치마크 스레드(#17)](https://github.com/jinwoo1125/ragsql/issues/17)에 댓글로 결과를 공유해 주세요.

#### 실제 임베딩 50만·100만 청크

Apple M6와 RAM 24 GiB에서 DuckDB 2.0.1(스레드 6개)과 768차원
embeddinggemma를 사용했습니다. 필터 없이 `LIMIT 10`으로 시간을 재고,
DOUBLE 정확 검색을 기준으로 Recall을 계산했습니다.

| 청크 | HNSW 빌드 | 피크 RSS | P50 / P95 | Recall@10 |
| ---: | ---: | ---: | ---: | ---: |
| 500,000 | 72.78초 | 6.50 GiB | 3.01 / 7.39 ms | 0.9967 |
| 1,000,000 | 172.01초 | 7.29 GiB | 3.26 / 17.83 ms | 0.9967 |

실험적 디스크 영속화는 정상 재오픈 시간을 줄였지만, 인덱스를 포함한 크래시 복구
4회가 모두 실패했습니다. RAGSQL은 파일을 다시 열면 메모리에 HNSW를 재빌드합니다.
필터별 실측과 수동 재빌드 절차는 [벡터 인덱스 운영 가이드](docs/vector-index-operations.md)에
정리했습니다. [#75](https://github.com/jinwoo1125/ragsql/issues/75), [#86](https://github.com/jinwoo1125/ragsql/issues/86).

---

## 기여 & 이슈

기여, 버그 제보, 기능 아이디어 모두 환영합니다!

1. **이슈 열기**: 버그나 문법 엣지 케이스를 찾았거나 새 옵티마이저 규칙·백엔드(예: `pgvector`, Qdrant, PDF 로더)를 제안하고 싶다면 GitHub Issue를 열어 주세요.
2. **Pull Request 제출**:
   - 저장소를 fork하고 기능 브랜치를 만드세요.
   - 변경은 작게 유지하고 새 동작에는 단위 테스트를 추가하세요.
   - PR을 열기 전에 모든 검사가 통과하는지 확인하세요:
     ```bash
     uv sync --extra dev
     uv run pytest
     uv run ruff check .
     uv run ruff format --check .
     ```
   - API 키, `.env` 파일, 로컬 데이터베이스 파일은 절대 커밋하지 마세요.

전체 RAGSQL v1.0.0 언어 명세와 EBNF 문법은 [docs/spec.md](docs/spec.md)를 참고하세요.

---

## 라이선스

이 프로젝트는 **MIT License**를 따릅니다. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
출처를 표시하면 소프트웨어를 자유롭게 사용, 복사, 수정, 병합, 게시, 배포, 서브라이선스 및 판매할 수 있습니다.
