"""테넌트 답변 설정 API — 기본값, 저장·복귀, 길이 경계, 힌트 변경 시 캐시 무효화, 테넌트 격리."""

import pytest
from sqlalchemy import func, select

from database import AsyncSessionLocal
from rag.models import AnswerCache as AnswerCacheRow
from rag.turn.prompt_texts import DEFAULT_DOMAIN_HINT
from schemas.kms import DOMAIN_HINT_MAX
from tests.conftest import register_faq, sse_answer
from tests.tenant_client import client_for


async def _seed_cache(tenant: str) -> None:
    async with AsyncSessionLocal() as s:
        s.add(
            AnswerCacheRow(
                tenant_id=tenant,
                query_text='환불 기간',
                answer='답',
                sources=[],
                source_doc_ids=[],
                query_embedding=[0.01] * 1024,
                model='test',
                cache_key='환불 기간',
            )
        )
        await s.commit()


async def _cache_count(tenant: str) -> int:
    async with AsyncSessionLocal() as s:
        stmt = select(func.count()).select_from(AnswerCacheRow).where(AnswerCacheRow.tenant_id == tenant)
        return (await s.execute(stmt)).scalar_one()


@pytest.mark.asyncio
async def test_행이_없으면_기본값(client, tenant_id):
    body = (await client.get('/kms/settings')).json()
    assert body == {'domain_hint': DEFAULT_DOMAIN_HINT, 'is_default': True, 'updated_at': None}


@pytest.mark.asyncio
async def test_저장하면_조회되고_빈_값은_기본값으로_돌아간다(client, tenant_id):
    saved = (await client.put('/kms/settings', json={'domain_hint': '  보험 청구 상담  '})).json()
    assert saved['domain_hint'] == '보험 청구 상담'
    assert saved['is_default'] is False
    assert saved['updated_at'] is not None
    assert (await client.get('/kms/settings')).json() == saved

    for reset in (None, '   '):
        body = (await client.put('/kms/settings', json={'domain_hint': reset})).json()
        assert body['domain_hint'] == DEFAULT_DOMAIN_HINT
        assert body['is_default'] is True


@pytest.mark.asyncio
async def test_길이_경계와_본문_형식(client, tenant_id):
    assert (await client.put('/kms/settings', json={'domain_hint': 'ㄱ' * DOMAIN_HINT_MAX})).status_code == 200
    res = await client.put('/kms/settings', json={'domain_hint': 'ㄱ' * (DOMAIN_HINT_MAX + 1)})
    assert res.status_code == 422
    assert ('body', 'domain_hint') in [tuple(e['loc']) for e in res.json()['detail']]
    assert (await client.put('/kms/settings', json={})).status_code == 422  # 키 누락
    assert (await client.put('/kms/settings', json={'domain_hint': 'a', 'domainHint': 'a'})).status_code == 422


@pytest.mark.asyncio
async def test_힌트가_바뀌면_그_테넌트_캐시만_지운다(client, tenant_id, other_tenant_id):
    await client.put('/kms/settings', json={'domain_hint': '보험 청구 상담'})
    await _seed_cache(tenant_id)
    await _seed_cache(other_tenant_id)

    await client.put('/kms/settings', json={'domain_hint': '보험 청구 상담'})  # 같은 값
    assert await _cache_count(tenant_id) == 1

    await client.put('/kms/settings', json={'domain_hint': '자동차 보험 상담'})
    assert await _cache_count(tenant_id) == 0
    assert await _cache_count(other_tenant_id) == 1


@pytest.mark.asyncio
async def test_처음_설정해도_기본값으로_만든_캐시를_지운다(client, tenant_id):
    await _seed_cache(tenant_id)
    await client.put('/kms/settings', json={'domain_hint': '보험 청구 상담'})
    assert await _cache_count(tenant_id) == 0


@pytest.mark.asyncio
async def test_다른_테넌트의_설정은_조회되지_않는다(client, tenant_id, other_tenant_id):
    await client.put('/kms/settings', json={'domain_hint': '보험 청구 상담'})
    async with client_for(other_tenant_id) as other:
        assert (await other.get('/kms/settings')).json()['is_default'] is True


@pytest.mark.asyncio
async def test_다른_테넌트의_힌트는_쓰이지_않는다(client, tenant_id, other_tenant_id, fake_llm, pass_gate):
    await client.put('/kms/settings', json={'domain_hint': '보험 청구 상담'})
    async with client_for(other_tenant_id) as other:
        await register_faq(other)
        res = await other.post('/kms/query', json={'query': '환불 기간 알려줘'})
    assert res.status_code == 200
    assert '테스트 답변입니다.' in sse_answer(res)

    injected = {kind: system for kind, system in fake_llm.system_prompts}
    assert DEFAULT_DOMAIN_HINT in injected['intent']
    assert all('보험 청구 상담' not in system for _, system in fake_llm.system_prompts)
