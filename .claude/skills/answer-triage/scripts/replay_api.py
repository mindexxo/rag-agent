"""골드 문항을 실제 화면 흐름대로 REST(SSE)로 재생한다 — 문항마다 새 대화방, multi_turn은 같은 방에 이전 턴 먼저.

  PYTHONPATH=. python .claude/skills/answer-triage/scripts/replay_api.py --prefix <골드 id 접두> --user test-user \
      --out eval/results/api_replay_<label>.jsonl [--gap 1.5] [--base http://localhost:19090]

알아둘 것 (전부 실측):
- 사용자당 동시 1(`user_concurrency_default`)이라 **순차로 보내도** 직전 스트림 done 직후면 429가 난다 — 슬롯 반환 지연.
  --gap 1.5(초)면 전부 통과한다. 429는 결과에 http=429로 남기고 계속 간다.
- 의미캐시는 테넌트 단위라 같은 질문을 두 번 재생하면 2회차는 cached=True로 1회차 답을 그대로 돌려준다.
  생으로 보려면 answer_cache에서 그 테넌트 행을 지우고 돌려라 (SKILL.md 참조).
- domain_hint는 요청이 아니라 테넌트 설정(`PUT /kms/settings`)에서 온다 — 힌트를 바꿔 재생하려면 설정을 먼저 바꾼다.
- 화면은 자기 X-User-Id(로그인 전 'test-user')로만 대화 목록을 본다 — 다른 --user로 돌리면 DB엔 있어도 화면엔 안 보인다.
"""
import argparse, asyncio, json, time
import httpx


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", required=True, help="골드 id 접두 (같은 배치 문항을 한꺼번에)")
    p.add_argument("--user", default="test-user"); p.add_argument("--tenant")
    p.add_argument("--out", required=True); p.add_argument("--gap", type=float, default=1.5)
    p.add_argument("--base", default="http://localhost:19090")
    return p.parse_args()


async def ask(client, base, headers, query, conversation_id=None):
    body = {"query": query}
    if conversation_id: body["conversation_id"] = conversation_id
    t0 = time.monotonic(); meta = done = err = None; text = []
    async with client.stream("POST", f"{base}/kms/query", headers=headers, json=body, timeout=300) as r:
        if r.status_code != 200:
            return {"http": r.status_code, "error": (await r.aread()).decode()[:200]}
        ev = None
        async for line in r.aiter_lines():
            if line.startswith("event:"): ev = line[6:].strip()
            elif line.startswith("data:"):
                d = json.loads(line[5:].strip() or "{}")
                if ev == "meta": meta = d
                elif ev == "delta": text.append(d if isinstance(d, str) else d.get("text", ""))
                elif ev == "done": done = d
                elif ev == "error": err = d
    return {"http": 200, "meta": meta, "done": done, "error": err, "answer": "".join(text),
            "wall_ms": int((time.monotonic() - t0) * 1000)}


async def main():
    a = parse()
    from eval.generation import load_gold, row_tenant
    rows = [g for g in load_gold() if g["id"].startswith(a.prefix)]
    if not rows: raise SystemExit(f"접두 {a.prefix} 문항 0건")
    recs = []
    async with httpx.AsyncClient() as client:
        for g in rows:
            tenant = a.tenant or row_tenant(g)
            H = {"X-Tenant-Id": tenant, "X-User-Id": a.user, "Content-Type": "application/json"}
            rec = {"id": g["id"], "type": g["type"], "query": g["query"], "expected_points": g.get("expected_points", []),
                   "has_evidence": g["has_evidence"], "must_not_contain": g.get("must_not_contain")}
            conv = None
            for m in (g.get("conversation") or []):
                if m["role"] != "user": continue
                await asyncio.sleep(a.gap)
                pr = await ask(client, a.base, H, m["content"], conv)
                conv = (pr.get("meta") or {}).get("conversation_id", conv)
                rec.setdefault("prior_turns", []).append({"query": m["content"], "answer": pr.get("answer")})
            await asyncio.sleep(a.gap)
            r = await ask(client, a.base, H, g["query"], conv)
            rec.update(r); rec["conversation_id"] = (r.get("meta") or {}).get("conversation_id", conv)
            viol = [m for m in (rec.get("must_not_contain") or []) if m in (r.get("answer") or "")]
            print(f"{g['id']:24s} conv={rec['conversation_id']} http={r['http']} finish={(r.get('done') or {}).get('finish_reason')} "
                  f"cached={(r.get('meta') or {}).get('cached')} reason={(r.get('meta') or {}).get('reason')} "
                  f"cites={len((r.get('done') or {}).get('citations') or [])} {r.get('wall_ms')}ms" + (f" ⚠금지문구{viol}" if viol else ""), flush=True)
            recs.append(rec)
    with open(a.out, "w") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = sum(1 for r in recs if r["http"] == 200)
    print(f"saved {a.out}  {ok}/{len(recs)} ok, cached {sum(1 for r in recs if (r.get('meta') or {}).get('cached'))}")


asyncio.run(main())
