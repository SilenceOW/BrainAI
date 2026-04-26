import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from brainai_api.app import app


@pytest.mark.asyncio
async def test_health_returns_ok():
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            r = await ac.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "postgres" in body["components"]
