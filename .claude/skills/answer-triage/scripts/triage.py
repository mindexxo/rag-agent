"""오답 한 건을 축별로 해부한다 — 분류 → 검색 순위 → 생성 절제(운영 모델) → 대조 모델.

사용 (저장소 루트에서, PYTHONPATH=. 필수 — 스크립트 위치가 저장소 밖이라 import가 안 된다):
  PYTHONPATH=. python .claude/skills/answer-triage/scripts/triage.py --gold-id <골드 id>
  PYTHONPATH=. python .claude/skills/answer-triage/scripts/triage.py --tenant <테넌트> \
      --query "<운영에서 틀린 질문>" \
      --expect-file "<정답 문서 파일명>" --expect-snippet "<정답 청크에만 있는 문자열>" \
      --wrong-if "<오답이면 나오는 문구>" --neutral-query "<전제를 뺀 같은 질문>" \
      --patch "<본문의 모호한 구절>=><주어를 채운 구절>" --reference sonnet

판정 규칙은 SKILL.md의 표가 정본이다. 이 스크립트는 그 표의 입력값(각 조건의 정오)을 만들어 주고
마지막에 규칙대로 1차 판정을 찍는다 — 판정은 사람이 답변 원문을 읽고 확정한다.
"""
import argparse, asyncio, collections, dataclasses, re, sys

norm = lambda s: re.sub(r"[\s|]+", "", s or "")


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--gold-id", help="eval 골드 id (gold_private 포함). 주면 query·expected_chunks·must_not_contain을 거기서 읽는다")
    p.add_argument("--tenant"); p.add_argument("--query")
    p.add_argument("--expect-file", action="append", default=[]); p.add_argument("--expect-snippet", action="append", default=[])
    p.add_argument("--wrong-if", action="append", default=[], help="답변에 이 문자열이 있으면 오답 판정 (여러 번)")
    p.add_argument("--right-if", action="append", default=[], help="오답 문자열이 없고 이 문자열이 있으면 정답 판정 (없으면 '오답 문자열 부재'만으로 정답)")
    p.add_argument("--neutral-query", help="조건 B: 전제를 뺀 중립 질문")
    p.add_argument("--patch", action="append", default=[], help="조건 E: 정답 청크 본문 치환 'old=>new' (여러 번)")
    p.add_argument("--domain-hint", help="분류 조건 2: 이 도메인 힌트를 줬을 때 (테넌트 설정값을 넣어 본다)")
    p.add_argument("--reference", choices=["sonnet", "opus"], help="조건 A를 Claude로 돌려 모델 한계인지 가른다 (eval/claude_client)")
    p.add_argument("--reps", type=int, default=3); p.add_argument("--top", type=int, default=5, help="생성에 넣는 청크 수(운영과 동일하게)")
    p.add_argument("--skip-classify", action="store_true")
    return p.parse_args()


def judge_fn(wrong_if, right_if):
    def j(o):
        o = re.sub(r"\s+", " ", o)
        if any(w in o for w in wrong_if): return "✗"
        if not wrong_if and not right_if: return "?"       # 판정 기준이 없으면 모른다고 찍는다 — 가짜 ○를 만들지 않는다
        if right_if and not any(r in o for r in right_if): return "?"
        return "○"
    return j


ARTIFACTS = [
    (r"[가-힣A-Za-z]\s\d\)\s", "각주 표시가 본문에 인라인('PM 2)' 류) — docling 부산물, 모델이 토큰을 못 넘길 수 있다"),
    (r"<!-- image -->", "그림 자리표시(캡션 없음) — VLM 캡션이 안 붙은 그림"),
    (r"(Ver\.\s?\d\.\d.*){3,}", "개정 이력 여러 건이 한 줄 — 표 셀 내 줄바꿈 소실, 인접 항목 혼합 위험"),
]


async def main():
    a = parse()
    from database import AsyncSessionLocal
    from rag.clients import shared_aux_llm, shared_llm
    from rag.search.retriever import retrieve_candidates
    from rag.turn.prompts import build_knowledge_generation_prompt

    if a.gold_id:
        from eval.generation import load_gold, row_tenant
        g = next((x for x in load_gold() if x["id"] == a.gold_id), None)
        if not g: sys.exit(f"gold id 없음: {a.gold_id}")
        tenant, query = row_tenant(g), g["query"]
        expects = [(ec["filename"], ec["snippet"]) for ec in g.get("expected_chunks", [])]
        wrong_if = a.wrong_if or g.get("must_not_contain") or []
        print(f"# {a.gold_id} [{g['type']}] {query}\n  기대: {g.get('expected_points')}")
    else:
        if not (a.tenant and a.query and a.expect_file and a.expect_snippet):
            sys.exit("--gold-id 또는 (--tenant --query --expect-file --expect-snippet)")
        tenant, query = a.tenant, a.query
        expects = list(zip(a.expect_file, a.expect_snippet)); wrong_if = a.wrong_if
        print(f"# {query}")
    if not wrong_if:
        print("  ⚠ 오답 판정 문자열(--wrong-if / must_not_contain)이 없다 — 정오 표시는 전부 '?'가 된다. 답변 원문을 읽어라.")
    judge = judge_fn(wrong_if, a.right_if)
    llm = shared_llm  # 생성 — 운영과 같은 클라이언트
    verdict = {}

    # ── 1. 분류 ───────────────────────────────────────────────
    if not a.skip_classify:
        from rag.turn.guardrail import classify_and_guard
        print("\n## 1. 인텐트 분류")
        for hint in ([None] + ([a.domain_hint] if a.domain_hint else [])):
            rs = await asyncio.gather(*(classify_and_guard(shared_aux_llm, query, domain_hint=hint) for _ in range(5)))
            c = collections.Counter(r.intent for r in rs)
            print(f"  domain_hint={hint or '(기본)'}: {dict(c)}")
            verdict[f"classify_{'hint' if hint else 'default'}"] = c.most_common(1)[0][0]

    # ── 2. 검색 ───────────────────────────────────────────────
    print("\n## 2. 검색 순위")
    async with AsyncSessionLocal() as s:
        cands = (await retrieve_candidates(s, tenant, query, top_n=20)).chunks
    gold_chunks = [ch for ch in cands if any(ch.filename == f and norm(sn) in norm(ch.text) for f, sn in expects)]
    gold_ids = {ch.chunk_id for ch in gold_chunks}
    rank = next((i for i, ch in enumerate(cands, 1) if ch.chunk_id in gold_ids), None)
    for i, ch in enumerate(cands[:a.top], 1):
        print(f"  {'★' if ch.chunk_id in gold_ids else ' '}{i}. {ch.filename[:24]:24s} p{ch.page} 섹션={' > '.join(ch.heading_path)[:45]!r}")
    print(f"  정답 청크 순위: {rank}  (상위 20 안의 정답 청크 수 {len(gold_chunks)})")
    if len(gold_chunks) > 1:
        print("  ⚠ 같은 스니펫이 여러 청크에 있다 — resolve_gold는 첫 매치만 정답으로 잡는다(측정 함정). 골드에 두 번째 청크를 추가하라.")
    verdict["rank"] = rank
    if rank is None:
        print("  → 정답 청크가 상위 20에 없다. 검색 축(또는 스니펫 노후). 여기서 생성 절제는 의미 없다.")
    gold = gold_chunks[0] if gold_chunks else None
    if gold:
        print(f"\n## 2b. 정답 청크 결함 스캔 (heading_path={'없음 ⚠' if not gold.heading_path else '있음'})")
        for pat, why in ARTIFACTS:
            if re.search(pat, gold.text): print(f"  ⚠ {why}")
        print("  본문 앞 300자:", re.sub(r"\s+", " ", gold.text)[:300])

    # ── 3. 생성 절제 ───────────────────────────────────────────
    if gold:
        top = cands[:a.top]
        conds = {"A 원본(운영과 같은 청크)": (query, top)}
        if a.neutral_query: conds["B 중립 질문"] = (a.neutral_query, top)
        conds["D 정답 청크만"] = (query, [gold])
        if a.patch:
            t = gold.text
            for pch in a.patch:
                old, new = pch.split("=>", 1); t = t.replace(old, new)
            conds["E 본문 치환"] = (query, [dataclasses.replace(gold, text=t) if ch is gold else ch for ch in top])
        if gold.heading_path:
            conds["F 헤딩 제거"] = (query, [dataclasses.replace(gold, heading_path=[]) if ch is gold else ch for ch in top])
        print(f"\n## 3. 생성 절제 (운영 모델, 각 {a.reps}회)")
        for name, (q, ch) in conds.items():
            outs = await asyncio.gather(*(llm.acomplete(build_knowledge_generation_prompt(q, ch)) for _ in range(a.reps)))
            marks = "".join(judge(o) for o in outs); verdict[name[0]] = marks
            print(f"  {name}: {marks}")
            for o in outs: print("     ", re.sub(r"\s+", " ", o)[:150])

        if a.reference:
            from eval.claude_client import ClaudeCliClient
            cl = ClaudeCliClient(model=a.reference)
            outs = await asyncio.gather(*(cl.acomplete(build_knowledge_generation_prompt(query, top)) for _ in range(2)))
            marks = "".join(judge(o) for o in outs); verdict["ref"] = marks
            print(f"\n## 4. 대조 모델 claude {a.reference} (조건 A 그대로): {marks}")
            for o in outs: print("     ", re.sub(r"\s+", " ", o)[:150])

    # ── 5. 1차 판정 ───────────────────────────────────────────
    print("\n## 5. 1차 판정 (SKILL.md 표 기준 — 답변 원문으로 확정할 것)")
    wrong = lambda m: m and m.count("✗") >= len(m) / 2
    misrouted = verdict.get("classify_default") not in (None, "KNOWLEDGE")
    if misrouted:
        fixed = verdict.get("classify_hint") == "KNOWLEDGE"
        print(f"  분류 축: 기본 힌트에서 {verdict['classify_default']}" + (" → 테넌트 힌트로 KNOWLEDGE. **운영 설정(domain_hint)**" if fixed else ". 힌트로도 안 고쳐지면 분류기 프롬프트(#142 경계)"))
        print("  (분류에서 끊기면 검색·생성은 아예 안 돈다 — 아래 생성 조건은 '분류만 고치면 맞는가'의 확인용)")
    if "?" in "".join(v for k, v in verdict.items() if len(k) == 1):
        print("  ⚠ 판정 기준 문자열이 없어 '?'가 섞였다 — --wrong-if/--right-if를 주거나 답변 원문으로 판정하라")
    if rank is None: print("  검색 축(또는 골드 스니펫 노후)")
    elif rank > a.top: print(f"  검색 축: 정답 {rank}위 — 생성에 안 들어감. 리랭크/헤딩 유무 확인")
    elif wrong(verdict.get("A", "")):
        if not wrong(verdict.get("D", "✗")): print("  생성 축(소음 청크 경쟁): 정답 청크만 주면 맞음 → 2~5위 일반 규칙이 특수 규칙을 덮음")
        if "E" in verdict and not wrong(verdict["E"]): print("  파싱/문서 결함: 본문 치환으로 맞음 → 각주 표시·주어 없는 불릿·셀 줄바꿈 소실 확인")
        if "B" in verdict and not wrong(verdict["B"]): print("  유도 질문 동조: 중립 질문이면 맞음")
        if "ref" in verdict:
            print("  대조 모델 " + ("맞음 → **모델 품질 한계**(입력 레버로 완화 가능 여부는 위 조건들 참조)" if not wrong(verdict["ref"]) else "도 틀림 → 프롬프트/문서 자체의 한계"))
    elif not misrouted and verdict.get("A") and "?" not in verdict["A"]:
        print("  조건 A가 맞음 — 운영 오답은 캐시·히스토리(멀티턴)·domain_hint·온도 변동 중 하나. 실화면 재생(replay_api.py)으로 재현률부터 재라")
    from rag.search import os_client
    await os_client.close_client()


asyncio.run(main())
