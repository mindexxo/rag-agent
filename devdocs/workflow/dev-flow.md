# dev-flow — 기능 작업 표준 절차 (GitLab)

기능 하나를 **이슈 → 브랜치(워크트리) → 피처데브 → E2E 리스트 → 테스트 전환 → MR → 이슈 갱신** 순서로 끝낸다.
목적은 둘이다. 어떤 작업이든 같은 모양의 산출물(이슈·MR 설명·E2E 목록)이 남는 것, 그리고 **요구사항이 상세히 주어졌어도
탐색·질문·설계를 건너뛰지 않는 것**. "간단해 보인다"·"이미 알고 있다"는 생략 사유가 아니다 — 이 저장소에서 설계 초안의
사실 오류가 여러 번 나왔다. 경량 우회는 사용자가 명시적으로 승인한 경우에만.

이 파일이 정본이다. Claude Code는 `.claude/skills/dev-flow/SKILL.md`(어댑터 한 줄)로 여기에 온다.
GitLab 저장소에서 쓰는 절차다 — GitHub 저장소에서 작업할 때는 `.claude/skills/rag-flow/SKILL.md`를 쓴다.

인자: 작업 설명(자연어, 필수). `#N`이 있으면 그 이슈로, `branch=…`가 있으면 그 브랜치로.

## 0. 저장소 사실

- 원격은 GitLab, 기본 브랜치·MR 대상은 `development`. API는 `glab api`로 부르고 프로젝트는 `projects/:id/…`로 적는다
  (`:id`는 glab이 현재 원격에서 채운다 — 프로젝트 번호·주소를 문서에 적지 않는다).
- 브랜치 `<type>/issue-<N>-<slug>`, 커밋 메시지 형식은 AGENTS.md "작업 흐름"(`scripts/githooks/commit-msg`가 검사).
- 코드·문서·커밋에 나오는 옛 `#번호`는 GitHub 시절 이슈다(AGENTS.md "작업 흐름") — GitLab 이슈로 추측하지 마라.

시작할 때 한 번 확인한다:

- `git config --get core.hooksPath`가 `scripts/githooks`인가 — 아니면 훅이 조용히 건너뛰어진다(`tests/test_githooks.py`가 실패로 알린다)
- `glab auth status` — 안 되면 사용자에게 로그인을 요청한다

## 1. 이슈

1. `#N`이 있으면 그 이슈를 읽는다(`glab api projects/:id/issues/<N>`). 본문이 분석 결과와 다르면 **이슈를 먼저 최신화**한다 — 낡은 이슈를 근거로 설계하지 마라.
2. 없으면 키워드 2~3개로 `glab api "projects/:id/issues?search=…&state=all"`을 검색한다. **비슷한 게 있으면 후보를 보여주고 그것인지 묻는다** — 임의로 고르지 마라.
3. 없으면 만든다. 본문 틀:
   - `## 배경` — 왜 지금 하는가, 무엇이 문제인가. **실측 수치**(어느 커밋·어느 축인지 함께)와 선행 이슈
   - `## 범위` — 할 것과 **하지 않을 것**(기각·보류한 안도 한 줄씩, 이유와 함께)
   - `## 완료 기준` — 체크박스. 측정으로 닫히는 항목은 목표치를 적는다
   - `## 관련` — 이슈·MR 번호
   - 끝에 `🤖 Generated with [Claude Code](https://claude.com/claude-code)`
4. 이슈 번호를 이후 모든 산출물(브랜치 슬러그·커밋·MR)에 연결한다.

## 2. 브랜치(워크트리)

`git fetch --prune origin` 먼저. 같은 슬러그의 브랜치가 로컬·원격에 **있으면 그대로 쓴다** — 새로 만들지 마라.
같은 주제의 열린 MR 브랜치가 있어 그 위에 쌓아야 할지 애매하면 묻는다(스택이면 토대 MR이 먼저 머지되도록 순서를 잡는다).

```bash
git worktree add -b <type>/issue-<N>-<slug> ../consult-agent-issue<N> origin/development
cp .env ../consult-agent-issue<N>/.env   # 필수 — .env는 gitignore라 워크트리에 안 딸려온다
```

- 여러 세션이 같은 작업트리를 쓸 수 있어 항상 워크트리에서 한다. 이후 파일 작업은 워크트리 안에서만 — 원본 경로는 건드리지 마라.
- 측정이 필요한 작업이면 `eval/gold_private`·`eval/results`도 챙긴다(둘 다 gitignore).
- 훅은 `core.hooksPath`가 저장소 공용 설정이라 워크트리에서도 돈다.

## 3. 피처데브 (생략 금지)

`feature-dev` 스킬을 호출해 전 단계를 밟는다: **탐색 → 질문 → 설계 → 구현 → 리뷰**. 들어가기 전에 AGENTS.md "읽는 순서"대로 읽는다 —
`ARCHITECTURE.md`의 계층 규칙과 `devdocs/glossary.md`가 설계 오류의 단골 원인이다. 이전 세션에서 이미 했던 단계도 **크로스체크로 다시 한다**.

- 탐색: 탐색 에이전트 병렬 투입 + 반환된 핵심 파일을 직접 읽는다. 정의점은 `grep -rn "정의점"`으로 찾는다.
- 질문: 모호한 결정은 추측하지 말고 묻는다. **답이 뻔해 보여도 낸다** — 권장안을 붙이면 사용자 비용은 한 마디다.
- **결정은 축 하나씩.** 질문·설계·리뷰 지적은 전부 결정이다. 여럿이면 한 메시지에 다 묻지 않는다. 축 하나마다 ① 코드·문서에서
  확인한 사실 ② 대안 표(안 × 내용 × 대가) ③ 추천 1개와 이유를 적고 "a로 갈까?"로 묻는다. 사용자가 고르면 "결정 N = a"로 확정하고
  다음 축으로. 순서는 영향이 큰 것(경계·범위)부터.
- 설계는 표(대안 × 기준)로 비교하고 추천 1개와 이유를 쓴다. **구현은 사용자 승인 후에만.** 구현 중 새 결정이 필요하면 멈추고 묻는다.
- 설계에서 "반드시/절대" 문장이 나오면 `devdocs/invariants.md`에 한 줄 올리고 그 항목을 **강제하는 테스트**를 구현과 같이 짠다. 강제 칸을 비워 두지 않는다.
- 리뷰: 리뷰어 결과는 **수정하지 말고 먼저 보고**한다 — 전체 목록(심각도·파일:행·한 줄)을 보인 뒤 지적 하나씩 위 형식으로 묻는다.
  리뷰어 주장은 직접 확인한 뒤 옮긴다(틀린 지적도 온다). 리뷰어 프롬프트에 `devdocs/code-quality.md` "코드 품질 기준" 3·4·5번과 주석 기준을 넣는다 — 기계 검사가 없는 규칙이다.
- 요약에는 **무엇을 만들었나 / 핵심 결정 / 변경 파일 / 남은 것**을 쓴다.

**품질 게이트**(CI가 없어 여기서 강제한다) — 구현과 리뷰 사이에 돌린다.
- 새로 만든 파일과 크게 고친 파일은 `ruff format <파일>`·`ruff check --fix <파일>`(기존 파일 일괄 포맷은 하지 않는다).
- `pytest tests/test_code_quality.py tests/test_typecheck.py`가 통과해야 리뷰로 넘어간다. 실패 = 새 위반·악화다 — **고쳐서 통과시킨다**.
  고칠 수 없는 증가만 `QUALITY_BASELINE_UPDATE=1 QUALITY_ALLOW_GROWTH=1`로 기준선에 올리고 사유를 사용자에게 보고한 뒤 MR `## 테스트`에 적는다.
  경고("품질 개선 N건")가 나오면 `QUALITY_BASELINE_UPDATE=1`로 기준선을 조여 같은 MR에 넣는다.
- ruff가 없다는 skip은 통과가 아니다 — `pip install -r requirements.txt` 후 다시 돌린다.

**전체 테스트**: `pytest`(로컬 컨테이너 DB·Redis·OpenSearch)를 돌려 실패가 있으면 전부 명시한다. **운영 코드가 바뀌지 않은 MR**(테스트·문서·하네스만)은
전체를 돌리지 않는다 — 바뀐 테스트, 인접 파일(같은 픽스처·전역 상태), `tests/test_invariants_registry.py`·`tests/test_docs_freshness.py`·`tests/test_code_quality.py`를
돌리고 MR `## 테스트`에 "운영 코드 변경 없음 — 전체 생략"을 적는다. 이런 작업은 리뷰와 E2E(4·5절)도 생략한다(사용자 결정). 다른 세션이 테스트 컨테이너를 쓰는 중이면 전체 실행을 미룬다(스키마 재생성으로 서로 깨진다).

**측정 규율**: 프롬프트·설정·파서를 바꿔 측정할 때는 바뀐 결과물을 **값으로 검증한 뒤** 측정한다. 수치만 보고하지 말고 실제 생성물을 파일로
떨궈 사람이 읽게 한다. 오답의 원인 축이 애매하면 `answer-triage` 스킬로 가른 뒤 설계한다.

## 4. E2E 테스트 리스트업

자동 테스트가 통과했다고 끝이 아니다. 사람이 실제로 눌러봐야 하는 케이스를 체크박스로 만든다.

- 절로 나눈다 — 보통 `기능 동작` / `회귀` / `운영 확인(로그·지표·색인 상태)`
- 각 항목은 "무엇을 하면 → 무엇이 보여야 한다" 한 줄. 선행 조건(설정 토글·재인제스트 필요 등)은 절 맨 위에 인용문으로
- 단위 테스트가 이미 덮는 부분은 "(테스트 X로 검증됨, E2E는 재확인만)"을 달아 중복 작업을 막는다
- 환경이 필요해 지금 못 하는 항목(GPU·부하·외부 장애)은 그 이유를 적는다
- 이전 MR의 E2E 목록에서 **이번 변경으로 전제가 바뀐 항목**이 있으면 짚는다

## 5. E2E 항목의 테스트 전환 (MR 전, 생략 금지)

4절 목록을 항목마다 다시 보고 **테스트 코드로 옮길 수 있는지** 판정한 뒤, 옮길 수 있는 것은 짜서 **실제로 돌린다**. 판정은 **단위 먼저, 안 되면 통합**.

- 단위: DB·네트워크 없이 직접 호출할 수 있는 것. 여기서 덮을 수 있는 것을 통합으로 올리지 마라
- 통합: HTTP 왕복·DB 상태 전이·색인 반영처럼 실제 인프라를 거쳐야 의미가 생기는 것 — 인프라를 **실제로 띄워서 돌린다**. 스킵된 채 "단위 통과"만 보고 MR로 가지 마라
- 판정은 표로: `E2E 항목 | 테스트로(단위/통합) | 방법`. 옮기는 항목이 없다고 결론 나면 그 이유를 적는다
- 남기는 항목은 이유가 있어야 한다: 외부 장애 주입, 실제 모델 응답 품질, 부하, UI 육안 확인처럼 프로세스 안에서 재현 안 되는 것
- 전환 뒤 4절 목록을 갱신한다 — 옮긴 항목은 "(테스트 X로 검증됨, 재확인만)", 나머지만 수동 항목으로

## 6. MR

1. **커밋은 사용자가 시킬 때 한다.** 커밋 전 `git status`로 남의 변경이 섞이지 않았는지 확인한다. 스테이징·커밋은 이번 변경 파일만
   경로로 지정한다(`git commit -- <경로>`). 메시지는 AGENTS.md 형식 + 본문 불릿(판단 근거·실측치), 끝에 세션 지침의 Co-Authored-By 줄.
   deny는 하위 명령의 전체 문자열에 매칭된다 — 메시지 본문에도 막힌 명령·훅 우회 옵션 글자를 그대로 쓰지 않는다.
2. `git push -u origin <branch>`. `main`·`development` 직접 push는 `pre-push` 훅과 deny가 막는다.
3. MR 생성 — 본문을 JSON 파일로 만들어 넘긴다(따옴표·줄바꿈 이스케이프를 셸에 맡기지 않는다):
   ```bash
   glab api projects/:id/merge_requests -X POST -H 'Content-Type: application/json' --input <mr.json>
   # mr.json: {"source_branch": …, "target_branch": "development", "title": …, "description": …, "remove_source_branch": true}
   ```
   설명 틀:
   - 첫 줄 `Closes #N` — `development`가 기본 브랜치라 머지되면 GitLab이 이슈를 닫는다. 안 닫혔으면 7절에서 직접 닫는다
   - `## 요약` — 무엇이 어떻게 달라지나, 가능하면 **실제 출력 샘플**(바뀐 청크·답변·지표 전후)
   - `## 변경 내용` — 절별로. 공개 API 삭제·시그니처 변경·설정 기본값 변경·재인제스트 필요는 ⚠️로 따로
   - `## 테스트` — **수치는 손으로 쓰지 않는다**: `python -m pytest --junitxml=<경로>` 뒤 `python -m tests.evidence <경로>` 출력을 그대로 붙인다. 품질 게이트 결과(기준선을 조였으면 줄어든 수, 늘렸으면 사유)
   - `## 리뷰 반영` — 고친 것 / 보류한 것과 이유
   - `## E2E 테스트 리스트` — 5절에서 갱신한 목록(테스트로 옮긴 것과 수동으로 남긴 것 구분)
   - `## 문서` — AGENTS.md·`devdocs/invariants.md`·docstring 정의점 중 이 MR로 바뀐 것, `tests/test_docs_freshness.py` 결과
   - `## 후속` — 별도 MR로 미룬 것(이슈 번호)
   - 끝에 `🤖 Generated with [Claude Code](https://claude.com/claude-code)`
4. **머지는 사용자 지시로만.** 지시가 있으면 `glab api projects/:id/merge_requests/<iid>/merge -X PUT`. 머지 후 `git fetch --prune`,
   원본 트리에서 `git worktree remove ../consult-agent-issue<N>`, 로컬 브랜치 `-d` 정리 — 남겨 두지 않는다.

## 7. 이슈 갱신

- MR 생성 직후 이슈에 노트(`glab api projects/:id/issues/<N>/notes -X POST`): MR 링크 + 이 MR이 이슈 범위 중 어디까지인지.
- 머지 후 범위가 끝났으면 결과(실측치 전후)를 노트로 남긴다. 자동으로 닫히지 않았으면 `glab api projects/:id/issues/<N> -X PUT -f state_event=close`.
  일부만 끝났으면 남은 범위를 노트로 적고, 미룬 것은 새 이슈 번호를 받아 연결한다.

## 하지 말 것

AGENTS.md의 절대 규칙 전부, 더해서: 단계 건너뛰기 · force push(작업 브랜치도) · 훅 우회 옵션 · 경로 없는 전체 스테이징 ·
사용자 승인 전 구현 · 환경 없이 스킵된 통합 테스트를 "통과"로 보고 · 품질 게이트 실패를 사유 보고 없이 기준선 증가로 덮기.

## 가드레일 층위

운영 규칙은 글이 아니라 아래 층이 막는다. 층이 겹치는 건 서로의 구멍을 메우는 것이다 — 하나를 고치면 나머지도 같이 본다.

| 층 | 막는 것 | 우회 가능성 |
|---|---|---|
| GitLab 보호 브랜치(서버 설정) | 보호 브랜치 push·머지는 Maintainer만, force push 금지 | Maintainer는 직접 push할 수 있다 — 아래 층이 막는다 |
| `.claude/settings.json` deny | Claude가 쓰는 명령 문자열(전체 스테이징·강제 push·보호 브랜치 push·훅 우회) | Claude에만 걸리고 문자열 패턴이라 변형은 못 덮는다 — 못 막는 형태는 `tests/test_guardrails.py` docstring |
| git 훅 `scripts/githooks/` | 실제 git 동작 — 커밋 메시지 형식, 보호 브랜치 push. 사람·도구 공통 | `core.hooksPath` 미설정이면 조용히 안 돈다 → `tests/test_githooks.py`가 로컬에서 단언 |
| `tests/test_guardrails.py`·`tests/test_githooks.py` | 위 두 층이 빠지거나 꺼지지 않았는지, 훅이 실제로 막는지 | CI가 없어 로컬에서 돌리지 않으면 모른다 |
