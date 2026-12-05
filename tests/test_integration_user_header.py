"""대화의 주인 — 대화·질의는 X-User-Id가 필수고, 주인 없는 대화는 어느 층에서도 생기지 않는다."""

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from database import AsyncSessionLocal
from rag.models import Conversation
from rag.turn.service import RagService
from tests.tenant_client import client_for

CONVERSATION_ROUTES = [
    ('GET', '/kms/conversations', None),
    ('GET', '/kms/conversations/1/messages', None),
    ('PATCH', '/kms/messages/1/feedback', {'feedback': True}),
    ('POST', '/kms/messages/1/cancel', None),
    ('GET', '/kms/messages/1/events', None),
    ('PATCH', '/kms/conversations/1', {'title': '제목'}),
    ('DELETE', '/kms/conversations/1', None),
    ('POST', '/kms/query', {'query': '환불 기간 알려줘'}),
]


async def _conversation_count(tenant: str) -> int:
    async with AsyncSessionLocal() as s:
        stmt = select(func.count()).select_from(Conversation).where(Conversation.tenant_id == tenant)
        return (await s.execute(stmt)).scalar_one()


@pytest.mark.asyncio
@pytest.mark.parametrize(('method', 'path', 'body'), CONVERSATION_ROUTES)
async def test_대화_질의는_사용자_헤더가_없으면_422(tenant_id: str, method: str, path: str, body: dict | None) -> None:
    async with client_for(tenant_id, user=None) as anon:
        res = await anon.request(method, path, json=body)
    assert res.status_code == 422
    assert any(e['loc'] == ['header', 'x-user-id'] for e in res.json()['detail'])
    assert await _conversation_count(tenant_id) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(('value', 'error'), [('', 'string_too_short'), ('   ', 'string_pattern_mismatch')])
async def test_사용자_헤더가_비었거나_공백뿐이어도_422(tenant_id: str, value: str, error: str) -> None:
    async with client_for(tenant_id, user=value) as c:
        res = await c.get('/kms/conversations')
    assert res.status_code == 422
    assert [(e['loc'], e['type']) for e in res.json()['detail']] == [(['header', 'x-user-id'], error)]


@pytest.mark.asyncio
async def test_헤더가_있으면_자기_대화만_보이고_남의_대화는_404(
    tenant_id: str, fake_llm: object, pass_gate: None
) -> None:
    async with client_for(tenant_id, user='agent-a') as a, client_for(tenant_id, user='agent-b') as b:
        res = await a.post('/kms/query', json={'query': '안녕하세요'})
        assert res.status_code == 200
        listed = (await a.get('/kms/conversations')).json()
        assert listed['total'] == 1
        cid = listed['items'][0]['conversation_id']
        assert (await b.get('/kms/conversations')).json()['total'] == 0
        assert (await b.get(f'/kms/conversations/{cid}/messages')).status_code == 404
    async with AsyncSessionLocal() as s:
        assert (await s.get(Conversation, cid)).created_by == 'agent-a'


@pytest.mark.asyncio
@pytest.mark.parametrize('user_id', [None, ''])
async def test_대화를_여는_서비스_경로는_사용자_id가_없으면_대화를_만들지_않는다(
    tenant_id: str, user_id: str | None
) -> None:
    async with AsyncSessionLocal() as s:
        with pytest.raises(ValueError, match='user_id'):
            await RagService(tenant_id=tenant_id, session=s, user_id=user_id).prepare('환불 기간 알려줘')
    assert await _conversation_count(tenant_id) == 0


@pytest.mark.asyncio
async def test_DB는_주인_없는_대화를_거부한다(tenant_id: str) -> None:
    async with AsyncSessionLocal() as s:
        s.add(Conversation(tenant_id=tenant_id, created_by=None))
        with pytest.raises(IntegrityError):
            await s.commit()
