"""Week 1 acceptance: GET /health returns 200; input contract is configurable."""
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app


def test_health_returns_ok() -> None:
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"]


def test_input_contract_defaults() -> None:
    client = TestClient(create_app())
    body = client.get("/api/config").json()
    assert body == {
        "max_upload_mb": 10,
        "min_image_edge_px": 256,
        "allowed_mime_types": ["image/png", "image/jpeg"],
    }


def test_input_contract_is_configurable_from_env(monkeypatch) -> None:
    monkeypatch.setenv("MAX_UPLOAD_MB", "25")
    monkeypatch.setenv("ALLOWED_MIME_TYPES", "image/png")
    settings = Settings()
    assert settings.max_upload_mb == 25
    assert settings.max_upload_bytes == 25 * 1024 * 1024
    assert settings.allowed_mime_types == ["image/png"]


def test_cors_allows_configured_origin_only(monkeypatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173")
    try:
        client = TestClient(create_app())
        ok = client.get("/health", headers={"Origin": "http://localhost:5173"})
        bad = client.get("/health", headers={"Origin": "http://evil.example"})
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert "access-control-allow-origin" not in bad.headers
    finally:
        get_settings.cache_clear()
