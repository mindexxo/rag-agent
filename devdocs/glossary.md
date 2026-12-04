# 용어집 — 이름이 비슷해서 헷갈리는 것

정의가 아니라 "무엇과 무엇이 다른가"를 모은다. 새 이름을 지을 때 먼저 본다.

## 절대 동일시하지 말 것

이 목록은 실제로 혼동이 났던 것만 모았다. "왜 다른가"는 각 정의점 파일에 있다.

- `Document.status`(4값: pending|ready|failed|deleted — 전이는 pending→ready/failed/deleted뿐)
  ≠ `Message.status`(TurnStatus 5값) — 둘 다 `rag/models.py`.
- SSE 이벤트명 `EVENT_DONE`(`'done'`) ≠ `TurnStatus.DONE`. 어휘는 같지만 다른 축이다.
- `PreparedRag.route`의 `'blocked'`(소문자 문자열) ≠ `TurnStatus.BLOCKED`.
- **인용 5형제 — 전부 다른 것**: `Message.sources`(실제 인용된 출처 — 생성은 꼬리에서 확정, 캐시 히트는 복원, 그 외 빈 목록) /
  `Message.cited_docs`(실인용 **문서** 파일명 — FAQ 항목 인용은 `Message.cited_faq_ids`에 id로, #278) /
  `PreparedRag.sources`(인메모리 후보)
  / `ConversationMessage.citations`(API 응답 필터 결과) / SSE `done.citations`(생성 시점 재계산).
  다섯이 네 파일에 흩어져 있고(`rag/models.py`·`rag/turn/prepared.py`·`schemas/conversations.py`·
  `rag/turn/streaming.py`) 이 구분 자체를 설명하는 문장은 코드에 없다 — 여기가 유일한 설명이다.
  헷갈리면 각 정의 위치를 직접 열어 확인하라. (별개로 `rag/turn/citation_labels.py`는 "인용 번호
  순서"의 정의점이다 — 이름이 비슷하지만 다른 문제를 다룬다.)
- `RetrievalResult.no_evidence`(원시 판정) ≠ `PreparedRag.no_evidence`(첨부 보정 후 실제 판정).
- SSE `done`의 finish_reason(TurnStatus 어휘 — `rag/turn/streaming.py`의 `TurnResult`)
  ≠ LLM 레벨 finish_reason(`stop`/`length`/`other` 공통 어휘 — `RagService.last_finish_reason`, SSE로
  나가지 않고 지표 `kms_llm_finish_reason_total`·스팬 속성 전용, #129). 이름이 같지만 다른 축.
- `Message.intent`(DB 저장값) ≠ `RouteDecision.intent`(LLM 출력, RETRY는 저장 전 소멸)
  ≠ `PreparedRag.intent_label`(파생).
- 질의 3형제: `request.query` ≠ `original_query`(RETRY면 직전 실질 질문으로 치환) ≠ `standalone_query`(재작성).
- `schemas/query.py`의 `QueryRequest`·`QueryResponse`는 **죽은 레거시**다(참조처 0). 새 코드에서
  쓰지 마라. 실제로 쓰는 건 `schemas/kms.py`의 `KmsQueryRequest`.
