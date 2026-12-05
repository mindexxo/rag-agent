# AGENTS.md — 상담도우미(KMS) 백엔드 지도

에이전트용 벤더 중립 지도. **백과사전이 아니라 목차**다 — 반드시·절대 규칙은 `devdocs/invariants.md`(강제 테스트와 함께),
동작은 코드에 있고, 이 파일은 "어디를 보라"만 가리킨다.

이 파일은 에이전트 컨텍스트에 상시 주입된다. 그래서 두 가지 규율이 있다:
문장은 전부 검증된 사실이어야 하고(근거 없는 문장을 넣지 마라), 낡은 문장은 고치기 전에 지워라
— 틀린 채로 두는 것이 없는 것보다 나쁘다. 여기 적힌 경로·심볼·숫자는
`tests/test_docs_freshness.py`가 기계로 검증한다.


## 무엇인가

상담원용 지식 검색·답변 생성(RAG) 백엔드 — FastAPI 앱(`main.py`)과 arq 워커(`rag/worker.py`), PostgreSQL(`schema.sql`)과
OpenSearch(청크 색인). 검색+생성만 하고 도구 호출은 하지 않는다.

## 읽는 순서

| 질문 | 문서 |
|---|---|
| 층·의존 방향·지연 import | `ARCHITECTURE.md` |
| 반드시/절대 (+ 강제하는 테스트) | `devdocs/invariants.md` |
| 헷갈리는 이름(인용 5형제·질의 3형제·status 축 …) | `devdocs/glossary.md` — 새 이름을 지을 때 먼저 본다 |
| 골드·측정 축·측정 규율 | `devdocs/eval.md` |
| 주석 규약·품질 래칫·가드레일 | `devdocs/code-quality.md` |
| 기능 작업 절차 | GitHub 저장소: `.claude/skills/rag-flow/SKILL.md` · GitLab 저장소: `devdocs/workflow/dev-flow.md`(어댑터 `.claude/skills/dev-flow/SKILL.md`) |
| 테스트 증거 | `python -m tests.evidence <junit.xml> --issue N` → PR·MR 「테스트」절(파일 표 + 수용 기준 표). 손으로 쓰지 않는다 |

## 실행

- 서버: `uvicorn main:app --reload --port 19090`
- 워커(문서 업로드·정리 작업 시 필요): `arq rag.worker.WorkerSettings`
- OpenSearch(검색 저장소 — 청크는 여기에만 있다 #139): `.env.dev` 기본은 개발계(worker20) 인덱스. 로컬 컨테이너를
  쓰려면 `docker compose -f docker-compose.opensearch.yml up -d` 후 `.env`에서 `OPENSEARCH_URL` 오버라이드.
  못 붙어도 서버·워커는 기동되지만(ERROR 로그) 검색·색인이 안 된다.
- 색인 정합 복구: `python -m rag.os_reconcile`(대조만) / `--apply`(재등재·삭제). `eval/`이 아니라
  `rag/` 아래인 이유는 도커 이미지가 `eval/`을 빼기 때문이다 — 운영 복구 명령은 운영 이미지 안에 있어야 한다(#146).
- ICCS 앱 서버 배포: `deploy/`(compose·빌드/배포 스크립트·운영 설정 틀) — 절차는 `deploy/README.md`. 루트
  `docker-compose.yml`은 개발계용이다. 운영 이미지에는 `.env.dev`가 없다(값은 서버의 `kms.env`로만).
- 테스트: `pytest` — 전체 십수 분, 절반이 docling 변환 테스트(LLM·임베딩은 fake로 대체).
  DB·Redis·OpenSearch는 **로컬 컨테이너만** 쓴다(`docker-compose.test.yml`, 도커 필요) — 루트 `conftest.py`가 `.env`의
  개발계 주소를 로컬 포트로 덮고, 세션 시작마다 `up -d --wait`로 헬스체크까지 기다린다(떠 있으면 약 1초, 첫 기동은 OpenSearch 이미지 빌드).
  데이터는 tmpfs라 `docker compose -f docker-compose.test.yml down` 후 다시 띄우면 빈 스키마로 돌아온다.
  컨테이너는 워크트리끼리 공유한다 — DB 스키마는 `schema.sql` 내용 해시로 이름 붙인 `~/.cache/kms-test/` 사본을 마운트해,
  스키마가 같으면 다른 워크트리의 실행이 컨테이너를 다시 만들지 않는다(스키마가 다른 브랜치면 다시 만든다).
  DB 없이 순수 로직만 몇 초 만에 돌리려면 `pytest tests/test_service_pure.py tests/test_prompts.py
  tests/test_turn_status_contract.py tests/test_docs_freshness.py tests/test_code_quality.py
  tests/test_prompt_bytes.py`. 리팩토링의 동작 보존 증거는 프롬프트 = `tests/test_prompt_bytes.py`(모델에 가는 문자열 해시),
  청킹 = `python -m eval._golden_chunks`, 검색 순서 = `python -m eval._golden_order`(둘 다 전후 diff).
  (건수는 적지 않는다 — 테스트를 추가할 때마다 어긋나고, 린터가 잡아주지 못하는 종류다.)
- eval: 축별 실행 명령과 의존(DB·OpenSearch·TEI·LLM)은 `devdocs/eval.md`.

## 환경변수

우선순위: OS 환경변수 > `.env`(gitignore, 로컬 전용) > `.env.dev`(커밋됨, 개발계 공용).
없으면 무엇이 죽는지: `DATABASE_URL`→기동 즉시 실패, `OPENSEARCH_URL`(연결 불가)→기동은 되지만 검색·색인이
호출 시점에 실패(ERROR 로그), Redis→limiter·cancellation·스트림 재개, vLLM→인텐트·질의재작성·생성·캐시 재사용 판정,
TEI→인덱싱·검색·캐시(`EMBED_PROVIDER`·`RERANK_PROVIDER`가 tei가 아니면 그 자리에 상용 API·키, #289).
**비밀값은 이 파일에 적지 않는다** — `config.py`의 필드명만 참조하라.

## 정의점·절대규칙은 grep으로 찾아라

표로 박아두면 이 문서가 낡는다. 항상 최신인 방법을 쓴다:

- 정의점: `grep -rn "정의점" rag/ routers/ schemas/ eval/*.py`
- 절대규칙: `grep -rn "금지\|말 것" rag/ eval/*.py`
  — 밀도 최상위는 `rag/turn/prompt_texts.py`(모델에게 거는 규칙이라 성격이 다르다).

불변식 대장 `devdocs/invariants.md`는 예외로 표다 — 규칙 한 줄과 그것을 강제하는 테스트의 연결이라, 낡으면
`tests/test_invariants_registry.py`가 깨진다(#312). 강제 칸이 `—`인 것이 할 일이다.

## 아직 없는 것 / 확인 불가한 것 — 지어내지 마라

- 도구 호출(파일 읽기·쓰기)은 스콥 밖이다. 이 시스템은 검색+생성만 한다.
- `§`·`1.5.X` 같은 절 번호는 `docs_internal/`(gitignore된 기획 문서)을 가리킨다. 그 디렉터리가
  없는 워크트리에서 이런 참조를 만나면 **"확인 불가"로 보고하라** — 존재나 내용을 추측하지 마라.
- 여러 세션이 같은 워킹트리를 공유할 수 있다. 커밋 전 `git status`로 남의 변경이 섞이지 않았는지
  확인하라. 독립 작업이 필요하면 `git worktree`를 쓴다.

## 작업 흐름 — 단계를 건너뛰지 마라

**이슈 → 브랜치(워크트리) → 피처데브 → E2E 테스트케이스 리스트업 → 테스트 전환 → PR**

실행 절차는 "읽는 순서"의 기능 작업 절차 문서가 편다.

- **이슈 먼저**. 무엇을 왜 하는지 이슈에 적고 시작한다. 분석 결과가 이슈 본문과 다르면
  이슈를 먼저 최신화한다 — 낡은 이슈를 근거로 설계하지 마라.
- **브랜치는 `git worktree`로 딴다**. 다른 세션이 같은 워킹트리에서 동시에 작업 중일 수 있고,
  워크트리를 쓰면 서로의 변경에 영향받지 않는다. 워크트리 안에서 작업할 때 원본 저장소 경로의
  파일은 절대 건드리지 마라.
- **피처데브 단계를 생략하지 않는다**(탐색 → 질문 → 설계 → 구현 → 리뷰). "간단해 보인다"는
  생략 사유가 아니다 — 이 저장소에서 설계 초안의 사실 오류가 실제로 여러 번 나왔다.
- **피처데브 다음은 E2E 테스트케이스 리스트업이다.** 자동 테스트가 통과했다고 끝이 아니다.
  사람이 실제로 눌러봐야 하는 케이스를 전부 목록으로 만든다.
- **그 목록에서 테스트 코드로 옮길 수 있는 것은 PR 전에 옮겨 실제로 돌린다.** 항목마다
  단위/통합 중 무엇으로 가능한지 판정하고, 짜서 돌린 뒤 목록을 갱신한다. 환경이 없어 스킵된 채
  "단위 통과"만 보고 PR로 가지 마라. 수동으로 남기는 항목은 남기는 이유가 있어야 한다
  (외부 장애 주입·실제 모델 응답 품질·부하·UI 육안 확인처럼 프로세스 안에서 재현 안 되는 것).
- **PR은 마지막이다.** 갱신된 E2E 목록(테스트로 옮긴 것과 수동으로 남긴 것을 구분해)을 PR 본문에
  싣는다. 머지는 사용자 지시로만.
- **커밋 메시지 첫 줄은 `<접두>: 한국어 요약`** — 접두는 feat·fix·update·refactor·test·docs, 이슈 번호는 말미 괄호
  `(#N)`로(검사는 말미 괄호를 빼고 한국어를 본다). `scripts/githooks/commit-msg`가 검사한다(클론마다 한 번 `git config core.hooksPath scripts/githooks`).
- **옛 `#번호`는 GitHub `mindexxo/rag-agent`의 이슈·PR이다.** 이 저장소는 사내 GitLab으로 옮겨 가며, 옮기기 전의 코드 주석·문서·
  커밋 메시지에 나오는 번호는 GitLab 이슈 번호와 겹친다. 그 번호의 내용은 GitHub에서 찾고, GitLab 이슈로 추측하지 마라.
