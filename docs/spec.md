# RAGSQL 언어 명세 (v1.1.0)

> **목표**: RAG 파이프라인(문서 적재 → 하이브리드 검색 → 리랭킹 → LLM 답변 생성)을 표준 SQL 친화적인 선언형 쿼리로 표현하고, **규칙 기반 쿼리 옵티마이저**(시맨틱 캐싱, 메타데이터 프리필터 푸시다운, Adaptive Reranking)와 `EXPLAIN ANALYZE`로 더 빠르고 정확하게 실행·디버깅할 수 있는 로컬 쿼리 엔진.

---

## 1. 설계 원칙

1. **표준 SQL 확장형**: 기존 SQL 사용자와 LLM(Text-to-SQL) 모두 최소한의 학습으로 작성할 수 있도록 표준 SQL 구조를 유지한다.
2. **선언과 최적화의 분리**: 사용자는 *무엇을 찾을지*만 선언하고, 엔진의 쿼리 옵티마이저가 *어떻게 더 빠르고 정확하게 실행할지*(프리필터, 캐시 히트, 선택적 리랭킹)를 결정한다.
3. **모호성 없는 문법**: 모든 문장은 고유한 키워드(`INGEST`, `SELECT`, `ASK`, `EXPLAIN`, `SHOW`, `DROP`)로 시작하며, EBNF로 명확하게 파싱 가능해야 한다.
4. **관측성 우선**: `EXPLAIN` / `EXPLAIN ANALYZE`를 1급 문법으로 제공해 적용된 최적화 규칙, 실행 계획, 검색 청크, 단계별 지연 시간(ms)을 바로 확인할 수 있다.

---

## 2. 데이터 모델 (Collection)

RAGSQL에서 문서 청크가 저장되는 테이블을 **Collection**이라 부른다. 모든 Collection은 아래 기본 컬럼을 가진다.

| 컬럼명 | 타입 | 설명 |
| :--- | :--- | :--- |
| `chunk_id` | `STRING` | 청크 고유 ID |
| `doc_id` | `STRING` | 원본 문서 ID |
| `source` | `STRING` | 원본 파일 경로 또는 출처 |
| `content` | `STRING` | 청크 텍스트 본문 |
| `embedding` | `VECTOR` | 임베딩 벡터 |
| `metadata` | `JSON` | 사용자 정의 메타데이터 |

`SELECT *`는 `chunk_id`, `doc_id`, `source`, `content`, `score`, `metadata`를 반환한다. `embedding`은 내부 검색용이다. 최종 점수는 `SELECT *`의 `score` 또는 명시적 `SCORE()` 프로젝션으로 조회한다. 명시적 `score` 식별자는 동명의 메타데이터 키를 조회한다. 메타데이터는 `metadata` 전체 또는 개별 키로 조회할 수 있다.

* **메타데이터 단축 접근**: `SELECT` / `WHERE`에서 기본 컬럼 외의 식별자(예: `category`, `updated_at`)를 사용하면 자동으로 `metadata` 내부 필드로 해석한다.
* **특수 함수 `SCORE()`**: 벡터 검색, 하이브리드 검색, 리랭킹의 최종 관련도 점수를 반환한다.

---

## 3. 핵심 문법 (9종)

### 3.1 `INGEST` — 문서 적재 · 청킹 · 임베딩
파일을 읽어 청크로 나누고 임베딩을 생성해 Collection에 저장한다. Collection이 없으면 자동 생성한다.

```sql
INGEST FROM '<path_or_glob>'
INTO <collection>
[CHUNK BY (size = <int>, overlap = <int>)]
[EMBED USING '<model>']
[WITH METADATA (<key> = <literal>, ...)]
[WITH (<key> = <literal>, ...)]
[SYNC];
```

* 기본값: `size = 500`, `overlap = 50`, `strategy = 'size'`, `prefix = 'none'`, `model = 엔진 기본 임베딩 모델`
* **구조 인식 청킹(#80, 옵트인):** `CHUNK BY (strategy = 'markdown')`은 `.md`/`.markdown` 파일을 펜스 코드 블록 밖의 제목에서 나눈다. 본문 없는 제목은 아래 구역의 경로에만 남는다. 부모가 같은 이웃 구역은 합쳐서 `size` 이하이면 한 청크로 묶고(경로는 부모), `size`보다 긴 구역은 슬라이딩 윈도우로 나눈다. 청크마다 `section` 메타데이터(`A > B > C`)가 붙는다. 다른 형식에는 영향이 없다.
* **접두사(#80, 옵트인):** `CHUNK BY (prefix = 'title' | 'path')`는 청크 첫 줄에 `[라벨]`을 넣는다. `title`은 Markdown 첫 `#` 제목(없으면 파일 경로), `path`는 제목 경로(`strategy = 'markdown'`일 때), 코드의 바깥 정의(`파일 > 클래스 > 함수`, 들여쓰기로 판단), DOCX 제목·PPTX 슬라이드·XLSX 시트이며, 그 정보가 없으면 `title`과 같다. 접두사는 `content`에 저장되어 임베딩·BM25·LLM 컨텍스트에 모두 들어간다(색인 전용 열은 저장 형식 변경이 필요해 하지 않았다). `size`는 접두사를 뺀 본문 길이다. `EXPAND WINDOW`로 합친 이웃 청크에는 접두사가 반복될 수 있다.
* 지원 형식(확장자 기준): UTF-8 텍스트(`.md`, `.txt` 등), `.html`/`.htm`(보이는 텍스트만), `.jsonl`(레코드별 `"text"`/`"content"` 필드, 레코드 단위로 청킹), `.pdf`(`ragsql[pdf]` 또는 `ragsql[docs]` extra 필요), `.docx`/`.pptx`/`.xlsx`(표준 라이브러리 zip+XML, 의존성 없음), 소스코드(최상위 블록 단위 청킹)
* **로더 메타데이터(#83):** 로더가 청크마다 출처 정보를 넣는다. `.pdf`는 `page`(청크가 시작하는 페이지, 청크 경계는 이전과 같음), `.docx`는 `heading`(구역 제목), `.pptx`는 `slide`(발표 순서 번호, 슬라이드마다 따로 청킹), `.xlsx`는 `sheet`(시트 이름, 시트마다 따로 청킹), 소스코드는 `language`와 `symbol`(청크의 첫 정의 이름, 없으면 이어지는 정의). `WITH METADATA`에 같은 키가 있으면 그 값이 이긴다.
* **코드 청킹:** `size`보다 긴 최상위 블록은 Python, JS/TS, Go, Java, Rust 등 주요 언어에서 안쪽 정의(메서드 등) 줄에서 나눈다. 바로 위의 데코레이터·주석 줄은 정의와 같이 간다. 정의를 찾지 못하거나 조각이 여전히 길면 슬라이딩 윈도우로 나눈다. `size` 이하 블록의 청크는 이전과 같다.
* **제외 규칙(#83):** 와일드카드가 있는 패턴은 작업 디렉터리 아래 `.gitignore`(하위 디렉터리 것 포함, `!` 재포함 지원)와 기본 제외 목록(`ragsql.ignore.DEFAULT_IGNORES`)에 걸린 파일을 건너뛴다. 와일드카드 없는 경로는 항상 읽는다. `WITH (respect_gitignore = false)`로 끈다. 일반 `INGEST`에서 패턴에 맞은 파일이 모두 제외되면 이 옵션을 안내하는 `FileNotFoundError`가 난다. `SYNC`를 붙이면 모든 일치 파일이 제외된 경우에도 색인을 정리할 수 있다. 결과의 `files_ignored`에 제외한 파일 수가 담긴다.
* **읽을 수 없는 파일(#83):** UTF-8이 아닌 파일, 손상된 PDF·Office 파일, extra 없는 PDF, 크기 제한(10 MiB)을 넘는 파일은 건너뛰고 결과의 `files_skipped`에 `(source, 이유)`로 남긴다. 건너뛴 파일의 기존 청크는 지우지 않는다. 맞은 파일이 모두 실패하면 첫 오류를 그대로 낸다.
* 다시 적재한 문서는 이전 청크를 모두 교체한다. 비어 있게 된 파일도 이전 청크가 지워진다.
* **증분 임베딩(#79):** 다시 적재할 때 내용이 바뀌지 않은 청크는 컬렉션에 저장된 임베딩을 재사용하고, 바뀐 청크만 임베딩한다.
  * 같은 컬렉션 안에서 청크 텍스트가 같으면 재사용한다. 파일 이름이 바뀌거나 다른 문서로 옮겨진 텍스트도 해당된다.
  * 재사용 조건은 두 가지다. 이번 적재의 모델이 컬렉션에 기록된 모델과 같아야 하고, 재사용할 청크 하나를 다시 임베딩한 값(probe)이 저장된 벡터와 같아야 한다(코사인 1e-4 이내). 같은 모델 이름(또는 `default`) 뒤에서 임베딩 제공자가 바뀌었다면 probe가 다르게 나오므로 모든 청크를 다시 임베딩한다.
  * 저장 형식은 바뀌지 않는다(해시 열 없이 텍스트로 대조). 이전 버전에서 만든 파일에도 그대로 적용된다.
  * 결과의 `chunks_reused`에 재사용한 청크 수가 담기고, `EXPLAIN ANALYZE`의 `EmbedChunks` 단계에 `embedded=`(새로 임베딩한 텍스트 수, probe 포함)와 `reused=`가 나온다.

#### `SYNC` — 삭제·제외 파일 정리
`SYNC`를 붙이면, 이번 패턴에 해당하는 문서 중 디스크에서 사라졌거나 제외 규칙에 걸린 문서의 청크와 BM25 포스팅을 적재와 **같은 트랜잭션**에서 지운다. 기본값은 정리하지 않음이다. 그래서 `INGEST FROM 'hr/*.md' INTO kb` 다음에 `INGEST FROM 'eng/*.md' INTO kb`를 실행해도 hr 문서는 그대로다.

```sql
INGEST FROM 'docs/**/*.md' INTO kb SYNC;
EXPLAIN INGEST FROM 'docs/**/*.md' INTO kb SYNC;   -- 지울 문서 미리 보기 (아무것도 바꾸지 않음)
```

* 정리 대상: 컬렉션에 저장된 문서 중 `source`(루트 기준 상대 경로)가 패턴과 일치하고, 파일이 삭제됐거나 이번 패턴으로 찾은 경로가 제외 규칙에 걸린 문서. 범위 밖의 수동 적재 문서와 디스크의 파일은 그대로 남는다. 일치 여부는 `glob.glob(..., recursive=True)`와 같다. `*`·`?`·`[...]`는 한 단계 안에서만, `**`는 여러 단계와 일치하고, 끝의 `**`는 그 아래의 모든 파일과 일치한다. 와일드카드와 `**`는 `.`으로 시작하는 숨김 이름과 일치하지 않는다(구성요소가 `.`으로 시작하는 패턴은 예외). 패턴은 적재 때와 똑같이 루트에 붙여 해석하므로 `./docs/*.md`, `docs//*.md`, `../<루트 이름>/docs/*.md`, 루트 안을 가리키는 절대 경로도 같은 파일을 뜻한다. 와일드카드 앞의 고정 경로는 디스크에서 확인한다(`..`와 심볼릭 링크 디렉터리를 따라가며, 저장된 `source`도 실제 경로다).
* 정리하지 않는 패턴: 와일드카드 뒤에 `..`가 오는 패턴(`docs/**/../*.md`)은 어떤 파일과 일치할지가 디스크의 디렉터리 구조에 달려 있어 저장된 `source`만으로 판단할 수 없으므로 정리하지 않는다. 루트 밖을 가리키는 패턴도 정리하지 않는다. 이때도 적재 자체는 평소대로 한다.
* 제외 규칙에 걸린 경로는 이번 glob에서 실제로 발견된 경로를 사용한다. 제외된 심볼릭 링크 때문에 링크 대상의 색인을 지우지는 않는다. 삭제된 파일을 정리하기 전에는 파일이 디스크에 정말 없는지 다시 확인한다. `glob`은 읽을 수 없는 디렉터리(권한 없음 등)를 조용히 건너뛰므로, 패턴에 안 잡혔다는 것만으로는 삭제의 증거가 되지 않는다. 삭제를 확인할 수 없으면(권한 오류 등) 색인을 남긴다. 대소문자만 바꾼 이름 변경(대소문자를 구분하지 않는 파일시스템)은 새 이름으로 다시 적재되므로 이전 이름의 문서를 정리한다.
* 루트 밖 파일(`--allow-outside-root`로 적재)은 `source`에 파일 이름만 남으므로 정리하지 않는다. 루트 안 문서인지는 `doc_id`가 `source`의 해시와 같은지로 판별한다.
* 패턴에 맞는 파일이 하나도 없으면 `SYNC`가 있어도 지금처럼 에러를 내고 아무것도 지우지 않는다. 오타나 분리된 외장 디스크 때문에 컬렉션이 통째로 비는 일을 막기 위해서다. 정말 전부 지우려면 `DELETE FROM kb WHERE source LIKE 'docs/%'`(3.6)를 쓴다.
* `list_documents`가 없는 사용자 정의 백엔드에서 `SYNC`를 쓰면 `NotImplementedError`가 난다(`SYNC` 없는 적재는 그대로 동작한다).
* 결과의 `documents_pruned`에 정리한 문서 수가 담긴다. `EXPLAIN`/`EXPLAIN ANALYZE`에는 `Prune` 단계(정리할 문서 수와 최대 10개의 `source`)가 나온다. 시맨틱 캐시는 다른 적재처럼 무효화된다.

#### CSV · Parquet · DataFrame

```sql
INGEST FROM 'reports/*.parquet' INTO reports
CHUNK BY (size = 800, overlap = 80)
WITH (text_col = 'body', id_col = 'report_id', metadata_cols = 'team,year')
SYNC;
```

* `text_col`을 지정하면 표 형식 적재가 켜진다. `.csv`(헤더 포함)와 `.parquet`는 확장자로 판단한다. `format = 'csv' | 'parquet'`로 명시할 수 있다. Python에서는 `Engine.ingest_table(path, collection, text_col=...)`을 사용한다.
* `text_col`의 짧은 텍스트는 행당 한 청크가 된다. 긴 텍스트는 같은 `CHUNK BY` 크기, 겹침, Markdown 전략과 접두사 규칙으로 나눈다. 빈 문자열이나 NULL은 청크를 만들지 않는다.
* `id_col`의 비어 있지 않은 문자열 또는 정수는 파일 내에서 유일해야 한다. 문서 ID는 `source::id`이고 같은 ID를 다시 적재하면 기존 청크가 교체된다. `id_col`이 없으면 원본 순서에 따라 0부터 `source#row=<i>`를 사용한다. ID 구분자인 `%`, `:`, `#`가 파일 경로에 들어가면 문서 ID에서 퍼센트 인코딩한다.
* 텍스트와 ID를 뺀 열은 기본으로 메타데이터가 된다. `metadata_cols = 'team,year'`로 선택하거나 빈 문자열로 제외할 수 있다. Python API의 `metadata_cols`에는 열 이름 시퀀스를 준다. NULL 값은 생략하고 날짜와 시간은 문자열로 저장한다. `WITH METADATA`의 값이 우선한다.
* `SYNC`는 현재 스냅샷에서 빠진 행과 같은 패턴 안에서 삭제되거나 제외된 파일의 표 형식 행을 제거한다. 일반 문서 경로로 적재한 문서와 범위 밖 파일은 남는다. Python API는 `sync=True`를 사용한다. 표 형식 `EXPLAIN INGEST ... SYNC`는 정리 범위를 설명하고, 실제 정리 행 수는 `EXPLAIN ANALYZE`가 보여 준다.
* Python의 `Engine.ingest_dataframe(frame, collection, source='products', text_col=...)`에서 `source`는 스냅샷을 식별하는 이름이다. `Engine.register_dataframe('products', frame)`으로 등록하면 SQL에서 `INGEST FROM 'products' INTO kb WITH (format = 'dataframe', text_col = 'body')`로 읽을 수 있다. DataFrame의 `source`는 `dataframe:products`로 표시되며, 이 이름을 공유하는 Python과 SQL 적재는 같은 행을 갱신한다.

### 3.2 `SELECT` — 필터링 · 검색 · 리랭킹
메타데이터 필터링과 의미/키워드 검색, 리랭킹을 결합해 청크를 조회한다.

```sql
SELECT <projection_list>
FROM <collection> [, <collection> ...]
[JOIN <table> ON <collection>.<key> = <table>.<key>]
[WHERE <predicate>]
[ORDER BY <expr> [ASC | DESC]]
[PER <column> TOP <int>]
[LIMIT <int>]
[RERANK [BY '<model>'] TOP <int>]
[EXPAND WINDOW <int>];
```

#### `WHERE` 절에서 지원하는 검색 연산자
일반 비교 연산자(`=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `IS [NOT] NULL`, `[NOT] LIKE`, `AND`, `OR`, `NOT`, `(...)`)와 아래 RAG 전용 검색 연산자를 함께 사용할 수 있다.

#### 메타데이터 필터의 의미
모든 필터는 참/거짓 두 값으로만 평가되며, DuckDB SQL(prefilter, `DELETE`)과 Python(postfilter)에서 결과가 같다.
문자열 비교와 `LIKE`는 항상 대소문자를 구분하는 이진(코드 포인트) 비교이며, DuckDB 연결이나 컬럼에 `NOCASE` 같은 정렬 규칙이 설정되어 있어도 바뀌지 않는다.

| 연산자 | 참이 되는 경우 | 키가 없거나 값이 JSON `null` |
| :--- | :--- | :--- |
| `=`, `!=`, `<`, … , `IN` | 값과 리터럴이 같은 타입 계열(문자열·숫자·불리언)이고 비교가 참. 숫자는 배정밀도(DOUBLE)로 비교하며(2^53보다 큰 정수는 반올림됨), 값이 NaN이면 어떤 비교도 거짓 | 거짓 (`!=`도 거짓) |
| `k IS NULL` | 키가 없거나 값이 JSON `null` | 참 |
| `k IS NOT NULL` | 키가 있고 값이 `null`이 아님 | 거짓 |
| `k LIKE '<pattern>'` | 값이 문자열이고 패턴과 전체 일치 | 거짓 |
| `k NOT LIKE '<pattern>'` | 값이 문자열이고 패턴과 불일치 | 거짓 |
| `NOT <filter>` | 괄호 안 필터가 거짓 | 괄호 안 필터의 반대 |

* `LIKE` 패턴: `%`는 0개 이상의 아무 문자(줄바꿈 포함), `_`는 정확히 한 문자(한글·이모지도 한 문자)다. 대소문자를 구분한다. `\`는 다음 문자를 글자 그대로 취급한다(`'50\%'`, `'a\_b'`). 문자열 리터럴에서 `\\`는 백슬래시 하나가 되므로, 글자 그대로의 백슬래시는 `'a\\\\b'`처럼 쓴다(`a\b`와 일치). 패턴은 문자열 리터럴이어야 하며, 숫자·불리언이면 플래너 에러다.
* 기본 컬럼(`chunk_id`, `doc_id`, `source`, `content`)은 항상 문자열 값이 있으므로 `IS NULL`은 항상 거짓, `LIKE`는 그 값에 적용된다.
* `NOT`은 순수 논리 부정이다. 따라서 `NOT (category = 'hr')`는 `category` 키가 없는 청크도 포함하지만, `category != 'hr'`는 포함하지 않는다. `NOT`으로 RAG 검색 연산자를 감쌀 수는 없다.
* 이름이 `not`인 메타데이터 키(대소문자 구분: `not`, `NOT`, `Not`은 서로 다른 키)도 `not = 1`, `not IN (...)`, `not IS NULL`처럼 쓸 수 있다. 단 `not NOT LIKE '…'`가 모호하므로 이 키에는 `[NOT] LIKE`를 쓸 수 없다(문법 에러).

1. **벡터 유사도 검색**:
   ```sql
   content SIMILAR TO '<query>'
   ```
2. **키워드(BM25) 검색**:
   ```sql
   content KEYWORD MATCH '<query>'
   ```
   * 토큰화: 소문자로 바꾼 `[0-9A-Za-z가-힣]+` 단어. 3글자 이상 한글 단어는 글자 바이그램도 더한다(`배포했다` → `배포했다`, `배포`, `포했`, `했다`). 그래서 대부분의 어미·조사 변형이 바이그램으로 맞는다.
   * 알려진 한계(#73): 조사가 붙은 2글자 단어(`집에`)는 어간(`집`)과 맞지 않는다. 숫자에 붙은 한글(`101입니다`)은 한 단어가 된다. 띄어쓰기가 다른 복합어(`법인 카드` / `법인카드`)는 바이그램으로만 맞는다.
   * 변형 비교(#73, `benchmarks/run_korean_bm25.py`, 한국어 질의 103개): 2글자 단어 첫 음절 추가, 바이그램만, 트라이그램 추가, 조사·어미 제거 모두 현재 방식보다 의미 있게 낫지 않았다(키워드 MRR 0.88 → 최대 0.90, 하이브리드는 차이 없음). 그래서 기본 토크나이저를 유지한다.
3. **하이브리드 검색 (벡터 + BM25)**:
   ```sql
   content HYBRID MATCH '<query>' [(vector_weight = <float>, bm25_weight = <float>, fusion = 'weighted' | 'rrf', rrf_k = <int>)]
   ```
   * 기본 가중치: `vector_weight = 0.7`, `bm25_weight = 0.3` (0 이상, 합은 0보다 커야 함)
   * `fusion` (기본값 `'weighted'`, 대소문자 무시): 두 점수를 합치는 방식.
     * `'weighted'`: 후보 집합 안에서 벡터·BM25 점수를 각각 min-max 정규화한 뒤 가중 평균한다: `(vw * vec_norm + bw * bm25_norm) / (vw + bw)`.
     * `'rrf'` (Reciprocal Rank Fusion): 점수 값 대신 순위를 쓴다. 후보 집합 안에서 벡터·BM25 각각 점수 내림차순 1-based 순위 `rank`를 매기고(동점은 후보 순서 유지), 점수가 0 이하인 쪽은 기여를 0으로 둔다. 결합 점수는 `(vw / (rrf_k + rank_vec) + bw / (rrf_k + rank_bm25)) / (vw + bw)`이며, 점수 분포나 스케일이 달라도 영향을 받지 않는다.
   * `rrf_k` (기본값 `60`, `fusion = 'rrf'`에서만 허용): 양의 정수. 클수록 상위 순위 간 차이가 줄어든다.
   * 두 방식 모두 순위·정규화는 메타데이터 필터를 적용한 후보 집합 기준이므로 prefilter와 postfilter는 같은 점수를 낸다. `fusion`과 `rrf_k`는 시맨틱 캐시 키에 포함된다.
   * RRF 점수는 최대 `1 / (rrf_k + 1)`로 압축되어 1·2위의 상대 격차가 작으므로, 적응형 리랭킹(상대 격차 15% 이상이면 생략)이 가중합보다 드물게 리랭크를 생략한다.

* 하나의 `SELECT` 문에는 긍정 검색 연산자를 최대 하나 사용하며, 메타데이터 필터와 `AND`로 결합한다. 검색 술어를 `OR`로 결합하면 `PlanError`가 난다.

#### `NOT SIMILAR TO` — 시맨틱 배제

```sql
SELECT source, SCORE() FROM kb
WHERE content SIMILAR TO '비동기 Python API'
  AND content NOT SIMILAR TO '장고 Celery 작업 큐' (delta = 0.05)
LIMIT 10;
```

* `content SIMILAR TO`와 최상위 `AND`로 결합하는 단일 배제어다. 단독 사용, 두 번째 배제어 또는 `EXPAND WINDOW`와의 조합은 `PlanError`가 난다.
* 긍정 질의와 배제어를 컬렉션에 설정된 모델로 한 배치에서 임베딩한다. `cosine(chunk, positive) - cosine(chunk, negative) > delta`인 청크만 통과한다. 유한한 숫자 `delta`의 기본값은 `0.0`이고 점수는 리랭킹 전까지 긍정 코사인이다.
* 후보 제한과 HNSW 인덱스가 있으면 긍정 유사도 기준으로 과다 추출하고 DOUBLE 점수로 마진을 판정한다. 통과한 후보가 부족하면 FLOAT32 정확 스캔으로 가능한 후보를 유지한 뒤 DOUBLE로 마진과 순위를 다시 계산한다. 인덱스 없는 검색은 DOUBLE 정확 스캔을 사용한다.
* 배제어를 쓰는 `SELECT`와 이를 컨텍스트로 쓰는 `ASK`는 시맨틱 캐시를 우회한다. `EXPLAIN ANALYZE`는 실제 폴백 경로를 표시하며, `debug=True`는 긍정·배제 점수와 상대 마진을 제공한다.

#### 실행 순서
`WHERE (메타데이터 필터 + 검색)` → `PER <column> TOP <n>` (그룹별 상위 `n`개 추출) → `LIMIT` (1차 후보군 추출, 미지정 시 `RERANK`가 있으면 `max(top_k * 4, 20)`) → `RERANK ... TOP K` → `EXPAND WINDOW` → `ORDER BY` → `SELECT`

#### `PER <column> TOP <n>` — 그룹별 상위 N개 검색
* `WHERE`에 RAG 검색 술어(`SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH`)가 있을 때, `<column>` 값(기본 컬럼 `source`·`doc_id`·`chunk_id`·`content` 또는 메타데이터 키)별로 점수가 가장 높은 최대 `n`개(1 이상의 정수) 청크만 남긴다. 누락되거나 `null`인 값은 하나의 `NULL` 그룹으로 묶인다.
* `LIMIT`이 없으면 각 그룹에서 최대 `n`개씩 모두 반환하고(Full Partition), `LIMIT`과 함께 쓰면 전체 결과를 `LIMIT`개로 제한한다(Cap).
* 정확한 윈도우 시맨틱을 보장하기 위해 HNSW 근사 인덱스를 우회하고 정확 검색(`ROW_NUMBER() OVER (PARTITION BY ...)`)을 사용한다. `metadata` 자체는 파티션 컬럼으로 쓸 수 없다.

* 적응형 리랭킹은 mock 리랭커에서 기본으로 켜진다. 실제 리랭커에서 적응형 생략을 쓰려면 `Engine(adaptive_rerank=True)` 또는 `--adaptive-rerank`를 지정한다. 옵티마이저를 끄면 적응형 규칙이 적용되지 않는다.
* 검색 술어(`SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH`)가 없는 단순 메타데이터/스캔 `SELECT`는 정렬할 점수가 없으므로, 표준 SQL과 동일하게 `ORDER BY`를 적용한 뒤 `LIMIT`을 적용한다.

#### `EXPAND WINDOW <n>` — 인접 청크 확장 · 병합
`LIMIT`과 `RERANK TOP`이 끝난 최종 결과(시드)마다 같은 `doc_id` 안에서 앞뒤 `n`개 청크까지 본문을 넓힌다. 답이 여러 청크에 걸친 문서를 `ASK`의 컨텍스트로 넘길 때 유용하다.

* `n`은 1 이상의 정수다. `0`, 음수, 실수, 불리언, 문자열은 플래너 에러다.
* 청크 위치: 문서 안에서 `INGEST`가 기록한 청크 순서(`chunk_index`)를 따른다. 순서 정보가 없는 청크(이 기능 이전에 적재한 `.duckdb` 파일, 백엔드 `upsert_chunks()` 직접 호출)는 적재(삽입) 순서로 대신한다.
* 구간: 시드 위치가 `i`이면 `[max(0, i - n), i + n]`이며 문서 끝을 넘지 않는다.
* 병합: 같은 문서에서 구간이 겹치거나 맞닿으면 하나의 연속 구간으로 합친다. 합친 구간은 결과 1행이 되며, 구간 안에서 가장 순위가 높은 시드의 위치와 `chunk_id`·`doc_id`·`source`·`SCORE()`·`metadata`를 유지하고 `content`만 구간 청크들을 문서 순서대로 빈 줄(`"\n\n"`)로 이어 붙인 것으로 바뀐다. 나머지 시드 행은 사라지므로 결과 행 수가 줄 수 있다. 다른 문서의 구간끼리는 합치지 않는다.
* 청킹 overlap(기본 50자)이 있으면 이어 붙인 본문에 겹치는 텍스트가 반복된다.
* 이웃 청크는 모든 시드에 대해 백엔드 SQL 1회로 가져온다. 결과가 비어 있으면 조회하지 않는다.
* `ORDER BY`는 병합된 결과에 적용된다. `EXPAND WINDOW`는 시맨틱 캐시 키에 포함되고, `EXPLAIN`에는 지정했을 때만 `ExpandWindow(window=n)` 단계가 나타난다.

```sql
SELECT chunk_id, content FROM docs
WHERE content HYBRID MATCH '신규 입사자 온보딩 일정'
LIMIT 5 RERANK TOP 3 EXPAND WINDOW 1;
```

#### 일반 테이블 조인과 권한 필터

```sql
SELECT kb.doc_id, content, acl.label
FROM kb JOIN acl ON kb.doc_id = acl.doc_id
WHERE acl.principal = 'alice' AND content SIMILAR TO '온보딩 일정'
LIMIT 5;
```

* 같은 DuckDB 데이터베이스의 `main` 스키마에서 일반 테이블 하나와 조인한다. 컬렉션의 `doc_id`, `source`, `chunk_id`와 테이블의 `VARCHAR` 열을 등호로 비교한다. 테이블 열을 거르는 조건은 `WHERE`의 최상위 `AND` 항에 `테이블.열 비교연산자 리터럴`로 쓴다. 문자열 비교는 이진 비교이며 NULL은 조인 키와 비교 조건에 일치하지 않는다.
* 권한 세미조인은 점수를 계산하기 전에 실행한다. 일치하는 행이 여럿이어도 후보 청크는 한 번만 들어간다. 벡터 검색은 기존 CBO의 정확 DOUBLE 스캔 경로를 사용한다. `EXPLAIN`에는 `PreSearchSemiJoin`과 물리 경로가 나온다.
* `테이블.열`을 투영하면 상위 결과에 대해서만, 권한 검사와 같은 DuckDB 읽기 스냅샷에서 값을 조회한다. 같은 키에 대해 투영 값이 서로 다른 행이 여럿이면 `PlanError`가 난다. 이 열을 `ORDER BY`에 넣을 수 없다. `SELECT *`는 컬렉션 열을 반환한다.
* 조인 시 시맨틱 캐시를 사용하지 않으며 `EXPAND WINDOW`는 지원하지 않는다. 접근 제한은 애플리케이션이 쿼리에 `JOIN`과 권한 조건을 넣어 적용한다.

#### 다중 컬렉션 검색

```sql
SELECT source, content, SCORE() FROM manuals, tickets
WHERE content HYBRID MATCH '온보딩 일정' LIMIT 5;
```

* `SIMILAR TO`와 `HYBRID MATCH`는 모든 컬렉션에 기록된 임베딩 모델과 차원이 같아야 한다. 다르면 임베딩 전에 `PlanError`가 난다. `KEYWORD MATCH`에는 이 제약이 없다.
* `SIMILAR TO`는 컬렉션별 후보를 원시 코사인 점수로 병합한다. `KEYWORD MATCH`와 `HYBRID MATCH`는 컬렉션별 순위를 `1 / (60 + rank)`로 바꿔 더한다. 컬렉션별 후보 수는 전역 후보 제한 `K`에 대해 `max(4*K, 20)`이며, 제한이 없으면 전체를 사용한다. 동일한 청크 ID와 본문은 하나로 합치고, 동점은 `FROM` 순서와 각 컬렉션의 순위를 따른다.
* 전역 후보 제한과 `RERANK`는 병합 이후에 적용된다. `EXPLAIN`에는 컬렉션별 검색과 `CollectionMerge`가 나온다. 다중 컬렉션 검색에서는 `JOIN`, `EXPAND WINDOW`, 시맨틱 캐시를 사용할 수 없다.

### 3.3 `ASK` — 컨텍스트 기반 LLM 답변 생성
`SELECT` 서브쿼리로 검색된 청크를 컨텍스트로 삼아 LLM 답변을 생성한다.

```sql
ASK '<question>'
WITH CONTEXT (
    <select_statement>
)
[USING MODEL '<model>']
[ABSTAIN BELOW <cosine>]
[WITH CITATIONS];
```

* 옵티마이저가 켜진 상태에서 `ASK`와 `SIMILAR TO`는 코사인 유사도 0.99 이상이며 숫자·코드 토큰(숫자를 포함한 코드, 밑줄로 연결한 식별자, 백틱으로 감싼 코드)이 순서대로 일치할 때 캐시를 재사용한다. `Engine(semantic_cache_threshold=...)`로 유사도 임계값을 조정할 수 있다.
* 반환 결과: `answer` (생성된 답변), `citations` (`WITH CITATIONS` 지정 시 참조한 `chunk_id`, `source`, `score` 목록), `model`
* `ABSTAIN BELOW`는 `SIMILAR TO` 컨텍스트에서만 쓸 수 있다. 유한한 코사인 임계값 `[-1, 1]`을 명시하며, 같은 값은 통과한다. 검색 직후 최고 코사인을 평가하므로 리랭크 점수와 순위 기반 결합 점수를 사용하지 않는다. 인덱스 경로에서는 실제로 검색된 후보가 기준이다.
* 게이트를 쓰면 ASK와 컨텍스트 SELECT의 시맨틱 캐시를 우회한다. 점수가 기준 미만이거나 컨텍스트가 비면 `abstained=True`와 무응답 메시지를 반환하고 리랭킹·LLM 호출·인용을 생략한다. Python 결과의 `context_confidence`에는 최고 코사인을, `abstain_below`에는 지정한 기준을 남긴다. `Engine.execute(sql, abstain_below=...)` 및 `AsyncEngine.execute`에서도 SQL 절 대신 임계값을 전달할 수 있다.

### 3.4 `EXPLAIN` — 실행 계획 및 성능 프로파일링
```sql
EXPLAIN <statement>;
EXPLAIN ANALYZE <statement>;
```

* `EXPLAIN`: 쿼리를 실행하지 않고 실행 단계, 변환된 백엔드 SQL, 사용할 모델 정보를 출력한다.
* `EXPLAIN ANALYZE`: 쿼리를 실제 실행하고 각 단계(Filter/Vector/BM25/Rerank/LLM)의 소요 시간(ms)과 후보 건수 변화를 출력한다.
* 검색에 `LIMIT`이 있고 postfilter가 아니면 DuckDB 백엔드는 두 물리 경로 중 하나를 고르고, 결과의 `backend_path`(CLI의 `Backend path:`)에 이유와 함께 표시한다(#59).
  * 컬렉션 행 수가 `CostConfig.single_scan_max_rows`(기본 500) 이하이면 전체를 한 번에 스캔한다(`single scan (rows=N <= 500)`).
  * 넘으면 `SIMILAR TO`는 DuckDB 안에서 정렬·`LIMIT`하고(`top-k pushdown`), `KEYWORD MATCH`/`HYBRID MATCH`는 점수 계산에 필요한 열만 먼저 읽은 뒤 상위 행만 다시 가져온다(`late materialization`).
  * 두 경로의 결과 행·점수·동점 순서는 같다. 행 수는 메타데이터 필터와 무관하게 컬렉션 전체 기준이며, 쓰기(`INGEST`, `DELETE`, `DROP`) 때마다 다시 센다. `DuckDBBackend(cost_config=CostConfig(single_scan_max_rows=0))`은 항상 두 단계 경로를 쓴다.
  * `explain_path`가 없는 커스텀 백엔드는 `backend_path`가 `None`이다.
  * `CREATE VECTOR INDEX`를 켠 컬렉션에서 후보 수가 있는 `SIMILAR TO`이면 `hnsw (approximate, rows=N)`이고, 백엔드 SQL은 HNSW 후보를 뽑는 1단계 문장이다(3.7). 필터가 있으면 고른 경로와 추정 선택도가 함께 나온다: `hnsw over-fetch (approximate, selectivity~S, candidates=M, rows=N)`, `hnsw filtered (approximate, selectivity~S, rows=N)`, 또는 `exact float32 scan + double rescore (selectivity~S < T), rows=N`(#66). 저선택도 경로는 float32로 정확 스캔한 뒤 DOUBLE 정밀도로 후보 점수를 다시 계산한다.

### 3.5 Collection 관리 (유틸리티)
```sql
SHOW COLLECTIONS;
DROP COLLECTION <collection>;
```

### 3.6 `DELETE FROM` — 청크 삭제
```sql
DELETE FROM <collection> [WHERE <metadata_filter>];
```

* `WHERE`에는 메타데이터 필터(3.2의 비교·`IS NULL`·`LIKE`·`NOT` 등)만 올 수 있다. `SIMILAR TO`, `NOT SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH`가 있으면 플래너 에러다.
* `WHERE`가 없으면 컬렉션의 모든 청크를 지운다. `DROP COLLECTION`과 달리 컬렉션 자체(임베딩 모델 등록 포함)는 남는다.
* 없는 컬렉션이면 `SELECT`와 같은 "does not exist" 에러를 낸다.
* 청크와 BM25 포스팅 역색인을 한 트랜잭션에서 함께 지우므로, 이후 `KEYWORD`/`HYBRID` 검색의 BM25 통계는 남은 청크만으로 계산된다.
* 해당 컬렉션의 시맨틱 캐시를 무효화하고, 결과로 `collection`과 `deleted_chunks`(삭제한 청크 수, 0일 수 있음)를 반환한다.
* `EXPLAIN DELETE ...`는 실행하지 않고 백엔드 SQL과 `DeleteChunks` 단계를 보여 준다. `EXPLAIN ANALYZE DELETE ...`는 실제로 삭제한다.

```sql
DELETE FROM hr_docs WHERE source LIKE 'archive/%' OR updated_at IS NULL;
```

### 3.7 `CREATE / DROP VECTOR INDEX` — 근사 벡터 인덱스 (#12, #61)
```sql
CREATE VECTOR INDEX ON <collection>;
DROP VECTOR INDEX ON <collection>;
```

* 명시적으로 켤 때만 쓴다(opt-in). 켜면 그 컬렉션에서 **후보 수 k가 정해진 `SIMILAR TO`**(메타데이터 prefilter가 있어도 된다, #61)가 HNSW 인덱스(DuckDB `vss` 확장)로 후보 k개를 찾는다. k는 `LIMIT`이고, `LIMIT` 없이 `RERANK`만 있으면 `max(top_k * 4, 20)`이다.
* 근사 검색이다. 돌려주는 행은 정확 검색과 같은 코사인(DOUBLE)으로 다시 점수를 매기고 `(점수 내림차순, rowid 오름차순)`으로 정렬하므로 점수와 동점 순서는 정확 검색과 같다. 다만 어떤 행이 상위 k에 드는지는 다를 수 있다(특히 점수가 같은 행이 많을 때).
* 필터가 있으면 질의마다 세 경로 중 하나를 고른다(#66). 인덱스용 메모리 테이블이 `doc_id`, `source`, `metadata`를 복사해 두므로 필터의 판정 규칙은 어느 경로든 정확 검색과 같다.
  * **선택도 추정**: 인덱스용 테이블에서 고정 시드로 뽑은 표본 2,000행(그보다 작은 컬렉션은 전체)에 필터를 적용해 남는 비율을 잰다. 표본과 추정값은 `INGEST`/`DELETE` 뒤 처음 쓸 때 다시 만든다.
  * **과다 추출(over-fetch)**: 추정 선택도가 `CostConfig.hnsw_overfetch_min_selectivity`(기본 0.075, #69) 이상이면, 필터 없는 인덱스 검색으로 후보 `ceil(2k / 선택도)`개(최대 `hnsw_overfetch_max_candidates`, 기본 2000)를 뽑고 다시 점수를 매길 때 필터를 적용한다.
  * **필터 HNSW**: 과다 추출이 선택되지 않고 추정 선택도가 `hnsw_filtered_min_selectivity`(기본 0.075) 이상이며 필터가 인덱스용 테이블의 열을 하나 이하로 읽으면 인덱스 검색 안에서 필터를 함께 적용한다(#61, #104). 기본 임계값이 같으므로 이 경로를 초기 선택에 쓰려면 `hnsw_filtered_min_selectivity`를 더 낮게 설정한다.
  * **정확 검색**: 선택도가 더 낮거나 필터 HNSW에 여러 열이 필요한 경우 인덱스용 메모리 테이블을 `FLOAT`로 훑고, k번째 `FLOAT` 점수에서 `FLOAT` 오차 한계(`16·dim·2⁻²⁴`) 안에 드는 행(점수가 NaN인 행 포함)을 모두 `DOUBLE`로 다시 점수 매긴다(#72). 그래서 행, 점수, 동점 순서가 `DOUBLE` 정확 검색과 같다. `CostConfig.hnsw_float_exact_scan=False`면 `DOUBLE` 스캔을 쓴다. 여러 열을 읽는 것이 정확 검색의 이유이면 `EXPLAIN`에 `filter reads multiple columns`를 표시한다.
  * 과다 추출에서 필터를 통과한 후보가 k개보다 적으면 기본값 `hnsw_overfetch_fallback="exact"`에 따라 정확 검색을 실행한다(#69). `"filtered"`를 지정하면 지원되는 필터에서 필터 HNSW를 먼저 시도하고(#68, #104), 여전히 k개를 못 채우면 정확 검색을 사용한다. 임계값을 1보다 크게 주면 해당 경로의 초기 선택에서 제외된다.
* **타입 필터 열(#70)**: 인덱스용 메모리 테이블은 만들 때 표본 2,000행에서 가장 많은 행에 있는 메타데이터 키를 최대 `CostConfig.hnsw_typed_filter_keys`(기본 16)개 골라, 각 키를 가장 흔한 JSON 타입(숫자, 문자열, 불리언)의 열로 함께 복사한다. 행의 값이 그 타입이 아니거나 없거나 null이면 열은 NULL이다. 인덱스용 테이블에 거는 필터는 값의 타입이 열과 같은 비교와 `LIKE`에서 JSON 대신 이 열을 읽으므로, 판정 결과는 JSON 술어와 같다. `IS NULL`과 다른 타입의 값은 JSON을 그대로 쓴다. 여러 메타데이터 키를 읽더라도 실제로 읽는 열이 `metadata` 하나면 필터 HNSW를 사용할 수 있다. 타입 필터 열은 메모리에만 있고 `.duckdb` 파일에는 쓰지 않는다.
* 일반 테이블 세미조인, `content`를 읽는 필터, postfilter, 후보 수가 없는 검색(`LIMIT`도 `RERANK`도 없음), `KEYWORD MATCH`, `HYBRID MATCH`는 인덱스가 켜져 있어도 정확 검색이다. 질의 벡터가 0 벡터일 때도 정확 검색이다.
* 켜짐 여부는 컬렉션 레지스트리(파일)에 저장된다. 인덱스 자체는 메모리에만 있다. 파일을 다시 열면 그 컬렉션의 첫 인덱스 검색 때 다시 만든다. 실험적 디스크 영속화는 크래시 복구 실험 4회가 모두 실패해 비활성화했다. 50만·100만 청크 실측과 재빌드 절차는 [운영 가이드](vector-index-operations.md)에 있다.
* `INGEST`/`DELETE`는 커밋 뒤 인덱스에도 반영된다. `DROP COLLECTION`은 인덱스 설정도 지운다. `DROP VECTOR INDEX` 뒤에는 결과가 정확 검색과 같다.
* 없는 컬렉션이면 "does not exist" 에러다. `vss` 확장을 불러올 수 없으면(오프라인 등) `CREATE`는 에러이고, 이미 켜진 파일은 정확 검색으로 동작한다.
* 이미 켜져(꺼져) 있으면 아무것도 바꾸지 않고 `changed=False`를 반환한다. 두 문장 모두 해당 컬렉션의 시맨틱 캐시를 무효화한다.
* `EXPLAIN CREATE VECTOR INDEX ...`는 실행하지 않고 `CreateVectorIndex` 단계를 보여 주며, `EXPLAIN ANALYZE`는 실제로 실행한다.
* 탐색 폭은 `DuckDBBackend(cost_config=CostConfig(hnsw_ef_search=256))`으로 정한다(기본 256, DuckDB 기본값은 64).

---

## 4. 대표 시나리오 5개 (검증 기준)

### 시나리오 1: 로컬 마크다운 문서 적재
```sql
INGEST FROM './sample_docs/*.md'
INTO company_docs
CHUNK BY (size = 400, overlap = 50)
EMBED USING 'mock-embed-v1'
WITH METADATA (category = '사내규정', year = 2026);
```
* **기대 결과**: 매칭된 파일이 청크로 분할·임베딩되어 `company_docs`에 적재되고, 적재된 파일 수와 청크 수를 반환.

### 시나리오 2: 메타데이터 필터 + 벡터 검색
```sql
SELECT chunk_id, content, source, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND year >= 2025
  AND content SIMILAR TO '연차 이월 규정'
LIMIT 5;
```
* **기대 결과**: 조건에 맞는 청크 중 벡터 유사도가 높은 상위 5건을 점수 내림차순으로 반환.

### 시나리오 3: 하이브리드 검색 + 리랭킹
```sql
SELECT chunk_id, content, source, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
LIMIT 20
RERANK BY 'mock-reranker-v1' TOP 5;
```
* **기대 결과**: 벡터+BM25 결합 점수로 상위 20개 후보를 뽑은 뒤, 리랭커로 재정렬한 최종 5건 반환.

### 시나리오 4: 출처 포함 RAG 답변 생성 (`ASK`)
```sql
ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
WITH CONTEXT (
    SELECT chunk_id, content, source
    FROM company_docs
    WHERE category = '사내규정'
      AND content HYBRID MATCH '연차 이월 최대 일수'
    LIMIT 20
    RERANK TOP 5
)
USING MODEL 'gpt-4o-mini'
WITH CITATIONS;
```
* **기대 결과**: 상위 5개 청크를 컨텍스트로 LLM 답변을 생성하고, 사용된 청크의 출처(`chunk_id`, `source`, `score`)를 함께 반환.

### 시나리오 5: `EXPLAIN ANALYZE` 디버깅
```sql
EXPLAIN ANALYZE
SELECT chunk_id, content, SCORE() AS score
FROM company_docs
WHERE content HYBRID MATCH '연차 이월'
LIMIT 10
RERANK TOP 3;
```
* **기대 결과**: 각 단계별(Vector Search, BM25 Search, Fusion, Rerank) 처리 건수, 소요 시간(ms), 생성된 내부 DuckDB SQL을 구조화된 리포트로 출력.

---

## 5. EBNF 초안 (2단계 파서 구현 기준)

> 키워드는 대소문자를 구분하지 않는다 (`SELECT` == `select`). 문자열 리터럴은 작은따옴표(`'...'`)를 사용한다.

```ebnf
start: statement ";"?

statement: explain_stmt
         | executable_stmt

explain_stmt: "EXPLAIN" "ANALYZE"? executable_stmt

executable_stmt: ingest_stmt
               | select_stmt
               | ask_stmt
               | show_collections_stmt
               | drop_collection_stmt
               | delete_stmt
               | create_vector_index_stmt
               | drop_vector_index_stmt

show_collections_stmt: "SHOW" "COLLECTIONS"
drop_collection_stmt: "DROP" "COLLECTION" IDENT
delete_stmt: "DELETE" "FROM" IDENT where_clause?
create_vector_index_stmt: "CREATE" "VECTOR" "INDEX" "ON" IDENT
drop_vector_index_stmt: "DROP" "VECTOR" "INDEX" "ON" IDENT

ingest_stmt: "INGEST" "FROM" STRING "INTO" IDENT
             chunk_clause?
             embed_clause?
             metadata_clause?
             ingest_options?
             "SYNC"?

chunk_clause: "CHUNK" "BY" "(" kv_list ")"
embed_clause: "EMBED" "USING" STRING
metadata_clause: "WITH" "METADATA" "(" kv_list ")"
ingest_options: "WITH" "(" kv_list ")"

select_stmt: "SELECT" projection_list
             "FROM" IDENT ("," IDENT)*
             join_clause?
             where_clause?
             order_clause?
             limit_clause?
             rerank_clause?
             expand_clause?

projection_list: "*" | projection ("," projection)*
join_clause: "JOIN" IDENT "ON" qualified_column "=" qualified_column
qualified_column: IDENT "." IDENT
projection: (IDENT | qualified_column | score_func) ("AS" IDENT)?
score_func: "SCORE" "(" ")"

where_clause: "WHERE" bool_expr
bool_expr: bool_term ("OR" bool_term)*
bool_term: bool_factor ("AND" bool_factor)*
bool_factor: "NOT" bool_factor
           | "(" bool_expr ")"
           | rag_predicate
           | comparison

rag_predicate: IDENT "SIMILAR" "TO" STRING
             | IDENT "NOT" "SIMILAR" "TO" STRING ("(" kv_list ")")?
             | IDENT "KEYWORD" "MATCH" STRING
             | IDENT "HYBRID" "MATCH" STRING ("(" kv_list ")")?

comparison: column comp_op literal
          | column "IN" "(" literal ("," literal)* ")"
          | column "IS" "NOT"? "NULL"
          | IDENT "NOT"? "LIKE" literal   -- 문자열 패턴만 플래너가 허용

column: IDENT | qualified_column | "NOT"  -- 한정 이름은 최상위 JOIN 비교에서만 허용

comp_op: "=" | "!=" | "<" | "<=" | ">" | ">="

order_clause: "ORDER" "BY" (IDENT | score_func) ("ASC" | "DESC")?
limit_clause: "LIMIT" INT
rerank_clause: "RERANK" ("BY" STRING)? "TOP" INT
expand_clause: "EXPAND" "WINDOW" literal   -- 1 이상의 정수만 플래너가 허용

ask_stmt: "ASK" STRING
          "WITH" "CONTEXT" "(" select_stmt ")"
          ("USING" "MODEL" STRING)?
          ("ABSTAIN" "BELOW" literal)?
          ("WITH" "CITATIONS")?

kv_list: kv_pair ("," kv_pair)*
kv_pair: IDENT "=" literal
literal: STRING | FLOAT | INT | BOOL
```

---

## 6. 지원 범위 밖 (Non-Goals)

* 여러 일반 테이블의 조인, `GROUP BY`, `HAVING`, 집계 함수(`COUNT`, `SUM` 등)
* `ASK ... WITH CONTEXT (...)` 외의 일반 중첩 서브쿼리
* `UPDATE` / 사용자 트랜잭션 (`DELETE FROM`은 3.6에서 지원)
* 사용자 정의 함수(UDF)

## 7. Python API와 선택 설치

`Engine`은 SQL을 실행하고, `ingest_table`과 `ingest_dataframe`으로 표 형식 데이터를
직접 적재할 수 있다. `AsyncEngine`은 같은 엔진의 작업을 스레드에서 직렬로 처리하고,
컨텍스트 매니저가 연결을 닫는다. 대기를 취소해도 이미 실행 중인 작업은 끝날 때까지
잠금을 유지한다. LangChain과 LlamaIndex 리트리버는 각 프레임워크를 추가 설치할 때
사용할 수 있다. [Python과 프레임워크 예제](../README.ko.md#비동기-실행).
