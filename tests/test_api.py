"""API integration tests — exercise the FastAPI gateway end-to-end with sqlite."""
import os
import uuid

import pytest

os.environ.setdefault("DATABASE_URL", f"sqlite+aiosqlite:///./test_daeg_{uuid.uuid4().hex}.db")
os.environ.setdefault("DEBUG", "true")

from httpx import ASGITransport, AsyncClient  # noqa: E402

from api.database import init_db  # noqa: E402
from api.main import app  # noqa: E402


@pytest.fixture
async def client():
    await init_db()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.mark.anyio
async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"


@pytest.mark.anyio
async def test_create_key_and_modulate_flow(client):
    create_resp = await client.post(
        "/auth/keys", json={"email": "test@example.com", "tier": "trial"}
    )
    assert create_resp.status_code == 200
    api_key = create_resp.json()["api_key"]
    assert api_key.startswith("dt_")

    status_resp = await client.get(
        "/auth/keys/status", headers={"X-API-Key": api_key}
    )
    assert status_resp.status_code == 200
    assert status_resp.json()["is_valid"] is True

    session_resp = await client.post(
        "/session/start", json={"api_key": api_key, "config": {}}
    )
    assert session_resp.status_code == 200
    session_id = session_resp.json()["session_id"]

    modulate_resp = await client.post(
        "/modulate",
        headers={"X-API-Key": api_key},
        json={
            "session_id": session_id,
            "gradients": [{"key": "p0", "values": [0.1, -0.2, 0.3], "shape": [3]}],
            "probs": [0.7, 0.1, 0.1, 0.1],
            "loss": 0.5,
            "rhythm": 0.1,
        },
    )
    assert modulate_resp.status_code == 200
    body = modulate_resp.json()
    assert len(body["gradients"][0]["values"]) == 3
    assert body["metrics"]["cognitive_state"] in {
        "INIT", "LEARN", "CONF", "PRIDE", "OVER",
        "UNCERT", "FOOL", "CURIOUS", "SURPRISE", "BALANCE",
    }

    end_resp = await client.post("/session/end", json={"session_id": session_id})
    assert end_resp.status_code == 200


@pytest.mark.anyio
async def test_modulate_unknown_session_returns_404(client):
    create_resp = await client.post(
        "/auth/keys", json={"email": "another@example.com", "tier": "trial"}
    )
    api_key = create_resp.json()["api_key"]

    resp = await client.post(
        "/modulate",
        headers={"X-API-Key": api_key},
        json={
            "session_id": "does-not-exist",
            "gradients": [{"key": "p0", "values": [0.1], "shape": [1]}],
            "probs": [0.5, 0.5],
            "loss": 0.1,
            "rhythm": 0.1,
        },
    )
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_modulate_without_api_key_is_unauthorized(client):
    resp = await client.post(
        "/modulate",
        json={
            "session_id": "x",
            "gradients": [{"key": "p0", "values": [0.1], "shape": [1]}],
            "probs": [0.5, 0.5],
            "loss": 0.1,
            "rhythm": 0.1,
        },
    )
    assert resp.status_code in (401, 422)


@pytest.fixture
def anyio_backend():
    return "asyncio"
