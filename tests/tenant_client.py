"""테넌트·사용자 헤더를 실은 인메모리 ASGI 클라이언트 — 교차 테넌트·헤더 없음 시나리오용."""

from httpx import ASGITransport, AsyncClient

TEST_USER = 'tester'  # 기본 클라이언트의 X-User-Id — 대화·질의는 이 헤더가 필수다


def client_for(tenant: str | None, user: str | None = TEST_USER) -> AsyncClient:
    """tenant·user가 None이면 그 헤더 없이 붙는다."""
    from main import app

    headers = {'X-Tenant-Id': tenant} if tenant is not None else {}
    if user is not None:
        headers['X-User-Id'] = user
    return AsyncClient(transport=ASGITransport(app=app), base_url='http://testserver', headers=headers)
