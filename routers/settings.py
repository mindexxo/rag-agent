"""테넌트 답변 설정 라우터 — 조회와 변경. 변경 시 캐시 무효화는 rag/tenant_settings.py가 한다."""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_session
from rag import tenant_settings
from rag.models import TenantSetting
from rag.turn.prompt_texts import DEFAULT_DOMAIN_HINT
from routers.deps import get_tenant_id
from schemas.kms import TenantSettingsResponse, TenantSettingsUpdateRequest

router = APIRouter(prefix='/kms')


def _to_response(setting: TenantSetting | None) -> TenantSettingsResponse:
    hint = setting.domain_hint if setting else None
    return TenantSettingsResponse(
        domain_hint=hint or DEFAULT_DOMAIN_HINT,
        is_default=hint is None,
        updated_at=setting.updated_at if setting else None,
    )


@router.get('/settings', response_model=TenantSettingsResponse)
async def get_settings(
    tenant_id: str = Depends(get_tenant_id),
    session: AsyncSession = Depends(get_session),
) -> TenantSettingsResponse:
    return _to_response(await tenant_settings.get_setting(session, tenant_id))


@router.put('/settings', response_model=TenantSettingsResponse)
async def update_settings(
    request: TenantSettingsUpdateRequest,
    tenant_id: str = Depends(get_tenant_id),
    session: AsyncSession = Depends(get_session),
) -> TenantSettingsResponse:
    return _to_response(await tenant_settings.update_domain_hint(session, tenant_id, request.domain_hint))
