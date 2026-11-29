"""테넌트별 답변 설정(tenant_settings)의 읽기·쓰기. 행이 없으면 기본값이고, 힌트가 바뀌면 그 테넌트 캐시를 비운다."""

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from rag.models import TenantSetting
from rag.turn import cache


def normalize_domain_hint(value: str | None) -> str | None:
    """공백뿐인 값은 None(기본값)으로 — 저장과 비교가 같은 기준을 쓰게."""
    stripped = (value or '').strip()
    return stripped or None


async def get_setting(session: AsyncSession, tenant_id: str) -> TenantSetting | None:
    return (
        await session.execute(select(TenantSetting).where(TenantSetting.tenant_id == tenant_id))
    ).scalar_one_or_none()


async def domain_hint_for(session: AsyncSession, tenant_id: str) -> str | None:
    """질의 프롬프트에 넣을 저장값. None이면 프롬프트 빌더가 기본값으로 채운다."""
    setting = await get_setting(session, tenant_id)
    return setting.domain_hint if setting else None


async def update_domain_hint(session: AsyncSession, tenant_id: str, domain_hint: str | None) -> TenantSetting:
    """힌트를 저장하고, 값이 바뀌었으면 같은 트랜잭션에서 테넌트 캐시를 비운다.

    캐시 키에 힌트가 들어가지 않아 옛 힌트로 만든 답이 그대로 재생되기 때문이다. 동시 변경은
    행 잠금으로 줄을 세운다 — 행이 없으면 먼저 빈 행을 만들어 잠글 대상을 확보한다.
    """
    hint = normalize_domain_hint(domain_hint)
    await session.execute(pg_insert(TenantSetting).values(tenant_id=tenant_id).on_conflict_do_nothing())
    setting = (
        await session.execute(select(TenantSetting).where(TenantSetting.tenant_id == tenant_id).with_for_update())
    ).scalar_one()
    if setting.domain_hint != hint:
        setting.domain_hint = hint
        await cache.invalidate_tenant(session, tenant_id)
    await session.commit()
    await session.refresh(setting)  # updated_at은 DB onupdate 값 — 응답에 실으려면 다시 읽는다
    return setting
