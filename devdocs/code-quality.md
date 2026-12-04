# 코드 규약·품질 기준

## 주석·리팩토링

리팩토링 6원칙을 따른다(특히 원칙 2: 동작 보존 — 리팩토링에 기능 변경을 섞지 마라).
**주석·docstring은 코드만 보고 빠르게 이해하기 어려운 함수·동작에 한해 간결하게** 쓴다(비자명한 순서·동시성·외부 시스템 제약 등).
히스토리성 — 이슈 번호·날짜·실측 경위·기각한 안·"전엔 이랬다" — 은 쓰지 않는다. 그건 이슈·PR·커밋에 있다. 코드를 그대로
다시 말하는 설명도 쓰지 않는다. 히스토리 표지는 `tests/test_code_quality.py`가 파일별로 래칫한다(새 파일 0, 기존은 늘지 않게).
기존 주석은 리팩토링(#304~#307)에서 이 기준으로 정리한다. 문서·주석도 코드와 같은 리뷰 대상이다. 한국어로 쓴다.

## 코드 품질 기준 — 래칫으로 강제한다(#302)

강제는 `tests/test_code_quality.py`(설정 `pyproject.toml`, 기준선 `tests/quality_baseline.json`)가 한다. 지금의 위반은
기준선에 동결돼 있고 **그보다 나빠지면 실패**한다(줄면 경고 — 정리한 PR이 `QUALITY_BASELINE_UPDATE=1 pytest
tests/test_code_quality.py`로 조인다). ruff는 `requirements.txt`에 버전 고정 — CI가 없으니(#90) 커밋 전에 돌린다.
불가피한 증가·이름 변경·기준선 충돌 처리는 그 파일 docstring.

1. **자동 강제(위반 0이 목표)**: Ruff 포매터, import 정렬, 미사용 코드, 버그 패턴. 새 파일은 처음부터 지킨다
   (`ruff format <파일>`, `ruff check --fix <파일>`). 기존분 일괄 정리는 #303.
2. **리뷰 신호(기존분은 동결, 새로 넘으면 막힌다 — 책임을 나눌 신호)**: 복잡도 10, 분기 12, 문장 50, 인자 5, 중첩 4, 함수 코드줄 50, 모듈 코드줄 300
   (코드줄 = 주석·docstring·빈 줄 제외). 쪼개는 것이 목적이 아니라 책임이 하나인지가 목적이다 — 잘게 흩어진 조각도 나쁜 구조다.
3. **데이터**: 고정 키 dict가 함수 경계를 넘으면 `dataclass`·`NamedTuple`. 외부 JSON 경계(골드 파일·OpenSearch 응답)는 `TypedDict`.
4. **클래스**: 상태와 불변식이 있을 때만. 상속 대신 조합, 인터페이스는 `Protocol`(#52 — 클래스를 모듈 함수로 되돌린 선례).
5. **타입**: 함수 시그니처에 힌트 — 기존 파일까지 ruff ANN 래칫이 막는다(인자·가변 인자·공개/특수/static/class 메서드 반환). **전 파일 mypy 오류 0**(`tests/test_typecheck.py` —
   동결 목록 `tests/typecheck_baseline.json`은 비어 있고 줄이기만 한다, #308).

6. **모듈 경계**(#310) — 공식 표준은 없고 실무 기준 넷이다. ① 같이 바뀌는 것끼리 묶는다(기능 단위 — 형식별·계층별 서랍이 아니라)
   ② 의존은 한 방향(`ARCHITECTURE.md` — `tests/test_architecture.py`가 강제) ③ 밖에서 쓰는 이름만 공개, 다른 모듈의 `_이름`을
   가져다 쓰면 경계가 새는 것(래칫) ④ 모듈은 하는 일을 한 문장으로 말할 수 있어야 한다(모듈 docstring — 래칫). 크기는 결과다.
   하위 패키지는 같은 접두어 모듈이 여럿이고 그 밖으로 나가는 import가 적을 때만 만든다(#286 실측: 지금은 아니다).

3·4·6①은 기계 검사가 없다(오탐이 많아 #90이 경고한 실패 모드) — 리뷰에서 본다.

7. **에이전트 가드레일**(#311): `.claude/settings.json`(커밋됨) deny가 경로 없는 전체 스테이징·강제 push·보호 브랜치(main·development)
   직접 push·훅 우회의 **흔한 형태**를 막는다(보안 경계 아님 — 못 막는 형태는 `tests/test_guardrails.py` docstring). 그 테스트가 deny가 빠지지 않았는지·
   평소 명령을 잘못 막지 않는지, 커밋된 설정(`.env*`·`docker-compose*`·`config.py`)에 평문 비밀값이 없는지 본다(공개 저장소).
   deny는 Claude에만 걸린다 — 사람·다른 도구는 git 훅 `scripts/githooks/`(커밋 메시지 형식·보호 브랜치 push 차단)가 막고,
   `tests/test_githooks.py`가 훅이 실제로 막는지와 로컬 클론에 `core.hooksPath`가 걸려 있는지 본다.
   개인 allow는 미추적 `.claude/settings.local.json`. PR 테스트 수치는 `tests/evidence.py` 출력을 붙인다.
