-- schema.sql — Phase 1 테이블 + 인덱스
-- 적용: psql postgres -f schema.sql
-- idempotent: 여러 번 돌려도 안전.
--
-- RLS는 사용하지 않는다 — 테넌트 격리는 애플리케이션 쿼리의 WHERE 절이 유일한 방어선이고,
-- 누락 검출은 통합 테스트가 담당한다. 규약 전문은 rag/models.py 모듈 docstring 참조.

CREATE EXTENSION IF NOT EXISTS vector;
-- 대화 히스토리 검색(#28)의 ILIKE 부분일치 인덱스용. 운영 DB가 이미 쓰는 확장이라 맞췄다.
-- 3-gram이라 검색어가 3글자 미만이면 인덱스를 못 탄다 — '배송'·'환불' 같은 2글자 상담
-- 키워드는 순차 스캔이 된다(수용한 한계, 이슈 #28 참조). 2글자를 인덱스로 태우려면
-- pg_bigm이 필요한데 운영에 없어서, 환경별 성능 차이를 만들지 않으려고 pg_trgm으로 통일.
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ---------- 폴더 (F2: 1단 그룹, 검색 참조 제어 전용) ----------
-- 트리 없음 — 계층이 필요해지면 parent_id 컬럼 추가로 확장.
CREATE TABLE IF NOT EXISTS folders (
    id            BIGSERIAL PRIMARY KEY,
    tenant_id     TEXT        NOT NULL,
    name          TEXT        NOT NULL,
    description   TEXT,
    is_searchable BOOLEAN     NOT NULL DEFAULT TRUE,   -- 폴더 단위 참조 on/off
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, name)
);

-- ---------- 문서 ----------
CREATE TABLE IF NOT EXISTS documents (
    id             BIGSERIAL PRIMARY KEY,
    tenant_id      TEXT        NOT NULL,
    filename       TEXT        NOT NULL,
    mime           TEXT        NOT NULL,
    blob_path      TEXT        NOT NULL,
    version        INTEGER     NOT NULL DEFAULT 1,
    is_active      BOOLEAN     NOT NULL DEFAULT FALSE,
    status         TEXT        NOT NULL DEFAULT 'pending',
    status_reason  TEXT,
    char_count     INTEGER,
    uploaded_by    TEXT,                       -- 등록자 (#164부터 저장 — X-User-Id 미전송 시 NULL. 이전 문서는 전부 NULL)
    uploaded_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    indexed_at     TIMESTAMPTZ,
    -- F1a: 표 설명 (xlsx 검색 보강용 — 업로드 시 입력, 워커가 청크에 병합). 표는 의미적으로 빈약해 검색 다리 필요
    description   TEXT,
    -- F2: 폴더 소속(미분류 허용) + 문서 단위 참조 on/off (is_active는 버전 정책 소관 — 별개)
    folder_id      BIGINT      REFERENCES folders(id) ON DELETE SET NULL,
    is_searchable  BOOLEAN     NOT NULL DEFAULT TRUE,
    UNIQUE (tenant_id, filename, version)
);
CREATE INDEX IF NOT EXISTS idx_docs_tenant_status
    ON documents (tenant_id, status);
CREATE UNIQUE INDEX IF NOT EXISTS uq_docs_one_active_per_name
    ON documents (tenant_id, filename)
    WHERE is_active = TRUE;
-- 파일명 부분일치 검색 (#176). 대화 제목·본문과 같은 이유 — ILIKE '%…%'는 선행 와일드카드라
-- btree를 못 탄다. documents는 업로드 때만 쓰므로 인덱스 유지 비용이 사실상 없다.
CREATE INDEX IF NOT EXISTS idx_docs_filename_trgm
    ON documents USING gin (filename gin_trgm_ops);
-- 기존 DB 반영 (2026-09-17, 목록 파일명 검색 #176):
--   CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_docs_filename_trgm
--       ON documents USING gin (filename gin_trgm_ops);
--   (CONCURRENTLY는 쓰기 락을 피한다 — 트랜잭션 블록 밖에서 단독 실행해야 한다)
-- filename은 애플리케이션 경계에서 NFC로 정규화된 값만 저장된다 (#34, text_norm.py).
-- 위 UNIQUE는 코드포인트 단위라, 정규형이 섞이면 시각적으로 같은 이름이 별개 문서로 통과한다.
--
-- 기존 DB 반영(#34) — NFD로 저장된 과거 행 정리. **UPDATE 전에 충돌을 먼저 확인할 것**:
--   ① 정규화 대상 확인
--      SELECT id, tenant_id, filename, version FROM documents
--       WHERE filename <> normalize(filename, NFC);
--   ② 정규화하면 제약이 깨지는 쌍이 있는지 (있으면 UPDATE가 실패한다 — 수동 정리 선행).
--      **두 제약을 각각 봐야 한다** — 아래 uq_docs_one_active_per_name는 부분 유니크라
--      version이 달라도 걸린다. NFD판·NFC판이 둘 다 active로 공존하는 게 이 버그의 전형이다.
--      -- ②-a UNIQUE (tenant_id, filename, version)
--      SELECT tenant_id, normalize(filename, NFC) AS nfc_name, version, count(*)
--        FROM documents GROUP BY 1, 2, 3 HAVING count(*) > 1;
--      -- ②-b uq_docs_one_active_per_name (tenant_id, filename) WHERE is_active
--      SELECT tenant_id, normalize(filename, NFC) AS nfc_name, count(*)
--        FROM documents WHERE is_active GROUP BY 1, 2 HAVING count(*) > 1;
--   ③ 적용
--      UPDATE documents SET filename = normalize(filename, NFC)
--       WHERE filename <> normalize(filename, NFC);
-- 청크 임베딩에도 파일명이 prefix로 들어가므로(rag/search/index_text.py) 정합을 완전히 맞추려면
-- 해당 문서 재인제스트가 이상적이다. 검색 품질 영향은 작아 각주·지표 복구는 UPDATE만으로 충분.

-- ---------- FAQ (F3: 전용 저장. 검색은 색인에 항목당 청크 1개 — 관문·원문반환 없음) ----------
-- FAQ 카테고리(#278): 폴더와 같은 1단 관리 분류. 검색에 영향 없음(참조 토글·설명 없음).
CREATE TABLE IF NOT EXISTS faq_categories (
    id         BIGSERIAL PRIMARY KEY,
    tenant_id  TEXT        NOT NULL,
    name       TEXT        NOT NULL,                 -- 길이 상한(50)은 앱(schemas/kms.py FAQ_CATEGORY_NAME_MAX)
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, name)
);

CREATE TABLE IF NOT EXISTS faqs (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   TEXT        NOT NULL,
    question    TEXT        NOT NULL,
    variants    JSONB       NOT NULL DEFAULT '[]',   -- 유사 질문(구어체 변형) 배열
    answer      TEXT        NOT NULL,
    is_active   BOOLEAN     NOT NULL DEFAULT TRUE,   -- 항목 단위 검색 on/off
    category_id BIGINT      REFERENCES faq_categories(id),   -- NULL = 미분류(#278). cascade 없음 — 소속 FAQ가 있으면 카테고리 삭제는 앱이 409
    created_by  TEXT,                                -- 등록자 X-User-Id(#278). 미전송·도입 전 행은 NULL
    updated_by  TEXT,                                -- 마지막 변경자 — updated_at과 같은 기준(모든 PATCH). 헤더 없으면 NULL로 덮는다
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, question)                     -- 대표 질문 중복 금지(#276). 유사 질문(variants)은 JSONB라 앱에서만 검사
);
CREATE INDEX IF NOT EXISTS idx_faqs_tenant ON faqs (tenant_id);
-- 기존 DB 반영(#276): ALTER TABLE faqs ADD CONSTRAINT faqs_tenant_id_question_key UNIQUE (tenant_id, question);
--   길이 상한(질문 100·유사 질문 100×10·답변 500)은 앱(schemas/kms.py FAQ_*_MAX)에만 둔다 — 컬럼은 TEXT 유지.
-- 기존 DB 반영(#278): CREATE TABLE IF NOT EXISTS faq_categories (… 위와 같음 …);
--                  ALTER TABLE faqs ADD COLUMN IF NOT EXISTS category_id BIGINT REFERENCES faq_categories(id);
--                  ALTER TABLE faqs ADD COLUMN IF NOT EXISTS created_by TEXT;
--                  ALTER TABLE faqs ADD COLUMN IF NOT EXISTS updated_by TEXT;

-- ---------- 청크: 이 DB에 없다 ----------
-- 본문·메타·벡터·어휘 필드는 OpenSearch 인덱스(rag/search/os_client.py MAPPING)에만 있다(#139).
-- 예전 PG 검색 인덱스 `chunks`는 기존 DB에 테이블만 남아 있을 수 있다 — 제거 절차는 하단 "#139 마이그레이션".

-- ---------- LLM 응답 캐시 ----------
-- 기존 DB 반영(#56): 인용 방식 전환(인라인 라벨 → 출처 꼬리)으로 옛 캐시 행(라벨 박힌
-- answer·후보 전체 sources)은 새 계약과 혼재 불가 — 배포 시 1회 실행:
--   TRUNCATE answer_cache;   -- 재생성 가능한 데이터라 안전
-- 기존 DB 반영 (2026-09-13, #153 — 재사용 판정기에 원문 쿼리 추가):
--   ALTER TABLE answer_cache ADD COLUMN IF NOT EXISTS original_query TEXT;
-- NULL 허용이 의도다. 도입 전 행은 원문을 복원할 방법이 없고, 판정기는 NULL을 '(없음)'으로
-- 받아 현행과 같은 판정을 낸다(실측) — 즉 기존 행의 동작이 바뀌지 않는다. TRUNCATE 불필요.
CREATE TABLE IF NOT EXISTS answer_cache (
    id               BIGSERIAL PRIMARY KEY,
    tenant_id        TEXT         NOT NULL,
    cache_key        TEXT         NOT NULL,
    query_text       TEXT         NOT NULL,       -- 재작성문(standalone). cache_key·임베딩의 기준
    original_query   TEXT,                        -- 사용자가 친 원문(#153). 판정기 입력 전용 — 키·임베딩에 안 섞는다
    query_embedding  VECTOR(1024) NOT NULL,
    answer           TEXT         NOT NULL,
    sources          JSONB        NOT NULL,
    source_doc_ids   BIGINT[]     NOT NULL,
    model            TEXT         NOT NULL,
    created_at       TIMESTAMPTZ  NOT NULL DEFAULT now(),
    last_hit_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    hit_count        INTEGER      NOT NULL DEFAULT 0,
    UNIQUE (tenant_id, cache_key)
);
CREATE INDEX IF NOT EXISTS idx_cache_src_doc_ids
    ON answer_cache USING GIN (source_doc_ids);
CREATE INDEX IF NOT EXISTS idx_cache_embedding_hnsw
    ON answer_cache USING hnsw (query_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS idx_cache_tenant_created
    ON answer_cache (tenant_id, created_at DESC);

-- ---------- 대화 (멀티턴) ----------
CREATE TABLE IF NOT EXISTS conversations (
    id           BIGSERIAL PRIMARY KEY,
    tenant_id    TEXT         NOT NULL,
    title        TEXT,
    created_by   TEXT         NOT NULL,      -- 대화 주인 X-User-Id (헤더 필수)
    created_at   TIMESTAMPTZ  NOT NULL DEFAULT now(),
    last_used_at TIMESTAMPTZ  NOT NULL DEFAULT now(),
    deleted_at   TIMESTAMPTZ                 -- 소프트 삭제 시각 (#10). NULL=활성 — 삭제 시각 자체가 감사 데이터
);
CREATE INDEX IF NOT EXISTS idx_conv_tenant_last
    ON conversations (tenant_id, last_used_at DESC);
-- 소유 조회 전용 (#28). 목록·검색·count가 전부 tenant+created_by+미삭제로 거르는데 위 인덱스엔
-- tenant뿐이라, 사용자 대화 100건을 찾으려고 테넌트 대화 2만 건을 훑고 버렸다(실측). 검색은
-- 그 2만 건마다 ILIKE·EXISTS를 평가해 1초가 걸렸고, 이 인덱스로 후보가 100건이 되며 사라진다:
--   목록 2.9→1.7ms / count 6.5ms(Seq Scan)→3.5ms / 검색 1125→9.5ms.
-- deleted_at 부분 인덱스인 이유: 조회 경로는 전부 미삭제만 보므로 삭제분을 넣을 이유가 없다.
CREATE INDEX IF NOT EXISTS idx_conv_owner_last
    ON conversations (tenant_id, created_by, last_used_at DESC)
    WHERE deleted_at IS NULL;
-- 제목 부분일치 검색 (#28). ILIKE '%…%'는 선행 와일드카드라 btree를 못 타므로 트라이그램 GIN.
CREATE INDEX IF NOT EXISTS idx_conv_title_trgm
    ON conversations USING gin (title gin_trgm_ops);

CREATE TABLE IF NOT EXISTS messages (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id BIGINT       NOT NULL REFERENCES conversations(id),  -- CASCADE 해제(#10): 삭제는 소프트 — 실수 하드 DELETE에도 이력 보존
    tenant_id       TEXT         NOT NULL,
    role            TEXT         NOT NULL,
    content         TEXT         NOT NULL,
    standalone_query TEXT,
    sources         JSONB,
    -- 채팅 첨부: 첨부한 턴의 user 메시지에 추출 텍스트가 함께 저장됨 [{filename, text}].
    -- 인덱싱 안 함(전역 검색과 격리), 질의 시 대화 내 첨부를 모아 컨텍스트에 주입.
    -- 고객 개인 문서 — 대화는 소프트 삭제(#10)라 메시지·첨부 이력이 감사 목적으로 보존됨.
    attachments     JSONB,
    status          TEXT         NOT NULL DEFAULT 'done',   -- assistant 생성 상태: generating|done|failed|blocked|cancelled (user 메시지는 항상 'done')
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    -- 운영 지표 씨앗 (2026-07-18)
    user_id         TEXT,        -- user 메시지: 질문한 상담원 (X-User-Id)
    latency_ms      INTEGER,     -- assistant 메시지: 생성 소요(ms)
    cache_kind      TEXT,        -- assistant 메시지: 'semantic'=캐시 재생, NULL=신규 생성
    cited_docs      JSONB,       -- assistant: 실인용 **문서** 파일명 배열 (저장 시 확정 — 문서 지표 집계는 이 컬럼만).
                                 -- **근거없음(ungrounded) = 이 배열과 cited_faq_ids가 둘 다 비어 있음** — 별도 컬럼 없다 (#61, #278).
                                 -- 옛 is_refusal(거절 문구 부분일치)을 대체한 판정이다. NULL도 없음으로 본다
                                 -- (rag/turn/history.py의 `m.cited_docs or []` 관례와 같은 결론).
                                 -- 주의: #56 이전 행은 인라인 인용 시절이라 이 컬럼이 비어 있어도
                                 -- 실제로는 근거를 댄 답변이다 — 그 구간 지표는 무의미하다.
                                 -- #278 전 행은 FAQ 인용이 'FAQ' 원소 하나로 여기 들어 있다(항목 불명) — 그대로 둔다.
    cited_faq_ids   JSONB,       -- assistant: 실인용 FAQ id 배열(#278) — FAQ 항목별 ref_count·근거없음 판정이 읽는다. 도입 전 행은 NULL
    question_message_id BIGINT REFERENCES messages(id) ON DELETE SET NULL,  -- assistant: 답한 user 메시지 (미답변 짝짓기)
    intent          TEXT,        -- assistant: 라우팅 결과 'KNOWLEDGE'|'OTHER' (2026-08-07 — 답변률 분모를 지식 질문으로 한정). NULL=차단 턴·컬럼 도입 전 행
    block_reason    TEXT,        -- assistant(status='blocked'): 입력 가드(classify_and_guard) 차단 사유. 출력 가드는 제거됨(#26)
    -- 인간 피드백 1단계 (#8): 상담원의 답변 평가 — cited_docs와 조인해 "👎가 몰리는 문서" 집계
    feedback        BOOLEAN,     -- assistant: TRUE=👍 FALSE=👎 NULL=미선택/취소
    feedback_tag    TEXT,        -- assistant: 👎 사유 슬러그(wrong_info|wrong_source|outdated_doc|insufficient). 검증은 앱(Pydantic Literal)
    feedback_text   TEXT         -- assistant: 👎 자유 서술 (옵셔널, 앱에서 500자 제한) — 태그가 못 잡는 사유 발굴용
);
-- 기존 DB 반영: ALTER TABLE messages ADD COLUMN IF NOT EXISTS intent TEXT;  (추가형 — 재구축 불필요)
-- 기존 DB 반영(#22): ALTER TABLE messages ADD COLUMN IF NOT EXISTS block_reason TEXT;
-- 기존 DB 반영(#8): ALTER TABLE messages ADD COLUMN IF NOT EXISTS feedback BOOLEAN;
--                  ALTER TABLE messages ADD COLUMN IF NOT EXISTS feedback_tag TEXT;
--                  ALTER TABLE messages ADD COLUMN IF NOT EXISTS feedback_text TEXT;
-- 기존 DB 반영(#61): 거절 문구 판정 폐기 — cited_docs 빈 배열이 그 자리를 대신한다.
--                  ALTER TABLE messages DROP COLUMN IF EXISTS is_refusal;
--   왜 재구성이 아니라 DROP인가: 이 컬럼은 문구 매칭 결과의 스냅샷이라 재계산이 불가능했고
--   (그게 "문구 변경에도 과거 통계 불변"이라는 원래 설명의 뜻이다), 대체 신호(cited_docs)는
--   이미 같은 행에 같은 시점으로 저장돼 있다. 과거 값이 사라지는 것은 인지하고 택한 손실 —
--   운영 배포 전이라(NCP↔사내GPU 사설연동 미비) 실사용 추이가 아직 없어 비용이 0인 시점이다.
CREATE INDEX IF NOT EXISTS idx_msg_conv_created
    ON messages (conversation_id, created_at);
-- 고착 generating 회수용 (#46) — 워커 cron이 1분마다 전역 스윕하는데, status 인덱스가 없으면
-- messages 전체를 매번 순차 스캔한다. generating 행만 담는 부분 인덱스라 크기가 사실상 0.
CREATE INDEX IF NOT EXISTS idx_msg_generating
    ON messages (created_at) WHERE status = 'generating';
-- 대화 내용 부분일치 검색 (#28). attachments는 대상 아님 — 고객 개인 문서 본문이라 검색 제외.
CREATE INDEX IF NOT EXISTS idx_msg_content_trgm
    ON messages USING gin (content gin_trgm_ops);
-- 기존 DB 반영(#46): CREATE INDEX IF NOT EXISTS idx_msg_generating ON messages (created_at) WHERE status = 'generating';
-- 기존 DB 반영(#409): ALTER TABLE conversations ALTER COLUMN created_by SET NOT NULL;  -- NULL 행이 있으면 실패한다(먼저 확인)
-- 기존 DB 반영(#28): CREATE EXTENSION IF NOT EXISTS pg_trgm;
--                   CREATE INDEX IF NOT EXISTS idx_conv_owner_last ON conversations (tenant_id, created_by, last_used_at DESC) WHERE deleted_at IS NULL;
--                   CREATE INDEX IF NOT EXISTS idx_conv_title_trgm  ON conversations USING gin (title gin_trgm_ops);
--                   CREATE INDEX IF NOT EXISTS idx_msg_content_trgm ON messages      USING gin (content gin_trgm_ops);

-- ---------- 동시 요청 상한 (테넌트별 오버라이드) ----------
-- 행이 없으면 config 기본값이 적용된다 — 이 테이블은 특정 테넌트만 다르게 줄 때 쓴다.
-- 실시간 in-flight 카운터는 Redis ZSET(rag/limiter.py). 여기엔 정책값만 있다.
-- 기본값은 config(CONCURRENCY_LIMIT_DEFAULT·USER_CONCURRENCY_DEFAULT)와 같은 값으로 유지할 것.
CREATE TABLE IF NOT EXISTS tenant_quotas (
    tenant_id           TEXT        PRIMARY KEY,
    concurrency_limit   INTEGER     NOT NULL DEFAULT 5,    -- 동시 in-flight (테넌트 합산) — #101 하향
    user_concurrency    INTEGER     NOT NULL DEFAULT 1,    -- 동시 in-flight (사용자별) — #101 하향
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- 기존 DB 반영(#24): 미사용 컬럼 제거 + 기본값 정합. 정의만 있고 코드가 읽지 않던 컬럼들 —
-- 값을 넣어도 아무 일이 일어나지 않는데 "동작한다"고 읽히는 상태였다.
-- ALTER TABLE tenant_quotas DROP COLUMN IF EXISTS rpm_limit;
-- ALTER TABLE tenant_quotas DROP COLUMN IF EXISTS user_rpm_limit;
-- ALTER TABLE tenant_quotas DROP COLUMN IF EXISTS daily_query_limit;
-- ALTER TABLE tenant_quotas DROP COLUMN IF EXISTS daily_upload_mb;
-- ALTER TABLE tenant_quotas DROP COLUMN IF EXISTS deep_mode_enabled;
-- ALTER TABLE tenant_quotas DROP COLUMN IF EXISTS deep_rpm_limit;
-- ALTER TABLE tenant_quotas DROP COLUMN IF EXISTS is_blocked;
-- ALTER TABLE tenant_quotas DROP COLUMN IF EXISTS block_reason;
-- ALTER TABLE tenant_quotas ALTER COLUMN concurrency_limit SET DEFAULT 10;   -- 8 → 10
-- ALTER TABLE tenant_quotas ALTER COLUMN user_concurrency  SET DEFAULT 10;   -- 3 → 10
-- 기존 DB 반영(#101, 부하 실측 후 하향): 기본값 정합 + 이미 기본값으로 박힌 quota 행 갱신.
-- 커스텀 값을 넣어둔 테넌트가 있으면 덮지 않도록 옛 기본값(10)인 행만 조인다.
-- ALTER TABLE tenant_quotas ALTER COLUMN concurrency_limit SET DEFAULT 5;    -- 10 → 5
-- ALTER TABLE tenant_quotas ALTER COLUMN user_concurrency  SET DEFAULT 1;    -- 10 → 1
-- UPDATE tenant_quotas SET concurrency_limit = 5 WHERE concurrency_limit = 10;
-- UPDATE tenant_quotas SET user_concurrency  = 1 WHERE user_concurrency  = 10;

-- ---------- 테넌트별 답변 설정 ----------
-- KMS 동작·답변 방식을 테넌트별로 바꾸는 값만 둔다(사용량 제한은 tenant_quotas). 행이 없으면 기본값이다 —
-- 테넌트를 추가할 때 KMS에서 할 일이 생기지 않게. 값은 PUT /kms/settings로만 바꾼다: 그 API가 힌트가
-- 바뀔 때 테넌트의 answer_cache를 같은 트랜잭션에서 비운다. DB를 직접 고치면 캐시가 옛 힌트로 남는다.
-- 기존 DB 반영: 아래 CREATE TABLE을 그대로 실행한다(신규 테이블, 데이터 이전 없음).
CREATE TABLE IF NOT EXISTS tenant_settings (
    tenant_id    TEXT        PRIMARY KEY,
    domain_hint  TEXT,                               -- NULL = 기본값(DEFAULT_DOMAIN_HINT). 길이 상한(200)은 앱(schemas/kms.py DOMAIN_HINT_MAX)
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ── #139 마이그레이션 — (구) chunks 테이블 제거 (아직 실행하지 않음) ─────────────
-- 코드에는 chunks가 더 없다(모델·DDL 모두 삭제, 2026-09-13). 기존 DB에 남은 테이블·행·벡터·인덱스는
-- 죽은 데이터다(실측 컬럼 3.4MB + HNSW 6.5MB, 868청크 기준 — 수십만 청크면 GB 단위). **순서를 지켜라** —
-- ①을 건너뛰면 청크의 백업 없는 유일 저장소(OpenSearch 단일 노드)가 생긴다.
--
--   ① OpenSearch 스냅샷 리포지터리 설정 + **복구 리허설 1회** (이슈 #139 결정 코멘트의 전제조건)
--   ② DROP INDEX IF EXISTS idx_chunks_dense_hnsw;  DROP INDEX IF EXISTS idx_chunks_lex_gin;
--   ③ DROP TABLE IF EXISTS chunks;
--
-- 되돌리기는 없다 — 복구는 OpenSearch 스냅샷이거나, 원본 파일(documents.blob_path) 재인제스션이다
-- (rag.os_reconcile --apply가 색인에 없는 ready 문서·FAQ를 대기열에 넣는다).
-- answer_cache.query_embedding은 이 정리의 대상이 아니다 — 의미캐시 자체가 쓰는 값이다.

-- ── #139 outbox — 색인 작업 대기열 (트랜잭셔널 outbox) ────────────────────────
-- 문서·FAQ·폴더 변경과 **같은 트랜잭션**에 "색인에 할 일"을 남긴다. 커밋되면 일이 반드시
-- 남아 있고 롤백되면 함께 사라진다 — 커밋과 등재가 원자적이라는 것이 이 패턴의 전부다.
-- 단일 워커가 1분 주기로 pending을 id 순으로 처리해 done으로 넘긴다(rag/outbox.py가 정의점).
-- 행은 지우지 않는다 — done/failed가 이력이자 관측 지점이다. 보존 정리는 나중에(스케줄러).
CREATE TABLE IF NOT EXISTS search_index_outbox (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   TEXT      NOT NULL,
    op          TEXT      NOT NULL,                       -- rag/outbox.py 상수 (INDEX_DOCUMENT 등)
    payload     JSONB     NOT NULL DEFAULT '{}'::jsonb,   -- id만 싣는다 — 처리 시점에 PG 최신값을 읽는다
    status      TEXT      NOT NULL DEFAULT 'pending',     -- pending | done | failed
    attempts    INTEGER   NOT NULL DEFAULT 0,
    last_error  TEXT,
    next_attempt_at TIMESTAMPTZ,                          -- 일시 실패의 다음 시도 시각(#185 지수 백오프). NULL=지금
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- 드레인은 pending만 id 순으로 읽는다 — done이 아무리 쌓여도 이 부분 인덱스만 훑는다.
-- next_attempt_at 필터는 이 인덱스 위에서 힙으로 건다 — pending 집합이 작아 별도 인덱스는 두지 않는다.
CREATE INDEX IF NOT EXISTS idx_outbox_pending ON search_index_outbox (id) WHERE status = 'pending';
-- 기존 DB 반영 (2026-09-20, #185 지수 백오프 — #139 때 지운 컬럼을 되살린다):
--   ALTER TABLE search_index_outbox ADD COLUMN IF NOT EXISTS next_attempt_at TIMESTAMPTZ;
-- 기존 DB 반영 (2026-09-11, 1차 outbox → status 모델로 전환):
--   ALTER TABLE search_index_outbox ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'pending';
--   ALTER TABLE search_index_outbox DROP COLUMN IF EXISTS next_attempt_at;
--   DROP INDEX IF EXISTS idx_outbox_ready;
-- 기존 DB 반영 (2026-09-15, 시각 컬럼 타입 통일 #164 — 이 테이블만 TIMESTAMP였다):
--   ALTER TABLE search_index_outbox
--     ALTER COLUMN created_at TYPE TIMESTAMPTZ USING created_at AT TIME ZONE 'UTC';
--   (기존 값은 서버 TimeZone이 Etc/UTC라 UTC 벽시계로 저장돼 있다 — 실조회로 확인)
--   CREATE INDEX IF NOT EXISTS idx_outbox_pending ON search_index_outbox (id) WHERE status = 'pending';
