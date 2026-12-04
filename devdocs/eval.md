# 평가 — 골드·측정 축·측정 규율

## 실행

`python -m eval.run_all --intent --condense --refusal --cache --other --retrieval --ragas`
축마다 의존이 다르다 — `--retrieval`은 DB+OpenSearch+TEI, `--cache`는 임베딩·리랭커(TEI)+DB+LLM
(검색이 rerank를 태우고, 히트 판정이 LLM 재사용 심사를 거친다 #113),
`--refusal`은 DB+LLM+TEI(`prepare()`가 검색을 태우므로 TEI가 필요하다 — 실수하기 쉽다),
`--other`는 DB+LLM(OTHER 라우팅은 검색을 건너뛴다), `--intent`·`--condense`는 LLM.
`--ragas`는 **미리 생성된 답변만 채점**한다(생성은 `python -m eval.generation`, 무겁다).

## 골드

**Q&A 측정 축이 읽는 골드는 `eval/gold_set_v2.jsonl` 하나뿐이다**(no_evidence 58 / trap 50). 축 전용 질문셋(intent·cache·condense 등)은
골드가 아니라 축마다 따로다(강제는 INV-82).
예외 하나: 사내 실문서 골드는 원문 발췌라 공개 저장소에 올리지 않고 gitignore된 eval/gold_private 디렉터리에
두며, `eval/generation.py`의 `load_gold`가 정본과 병합한다 — 검색축 `eval/retrieval_v2.py`가 이걸 읽는다.
질문셋 파일이 아예 없는 축도 있다 — `eval/retrieval_article.py`(조 번호, #238)·`eval/retrieval_keyword.py`(상담원식 키워드
질의, #248)는 실행할 때마다 색인에서 질문·정답을 만든다(공용부 `eval/axis_common.py`, 시드 고정).
테넌트별 분할 `eval/gold_v2/*.jsonl`은 구축용 초안이며 어느 측정 축도 읽지 않는다 —
읽는 것은 `eval/validate_gold_v2.py` 하나다. 그래서 둘은 어긋날 수 있고 실제로 어긋나 있다
(#88 실측 15건, 전부 `expected_docs`·`expected_chunks`. 추가로 #95의 고난도 90행과 trap `must_not_contain` 백필은 **정본에만 있다** — 분할본에는 없는 것이 정상이다). **gold를 고칠 때는 정본을 고쳐라.**

`python -m eval.validate_gold_v2`의 검사 범위를 오해하지 마라 — 분할본의 snippet이 테넌트 원본
문서에 실재하는지를 볼 뿐, 정본과 값이 같은지는 비교하지 않는다. 그래서 정본↔분할본 드리프트는
이 검증기로 잡히지 않는다.

측정 결과를 인용할 때는 **어느 커밋·어느 축인지 함께** 적는다.

## 측정 규율

프롬프트나 설정을 바꿔 측정할 때는 **바뀐 결과물을 값으로 검증한 뒤** 측정을
시작한다(조립이 틀린 채로 측정한 사고가 있었다). 수치만 보고하지 말고 실제 생성물을 파일로
떨궈 사람이 직접 읽을 수 있게 한다.
