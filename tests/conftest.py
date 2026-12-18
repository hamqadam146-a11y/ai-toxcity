import sys
import uuid
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hamqadam_safety.api.app import create_app  # noqa: E402
from hamqadam_safety.settings import Settings, load_settings  # noqa: E402

SERVICE = {"X-API-Key": "dev-service-key"}
MOD = {"X-API-Key": "dev-moderator-key"}
ADMIN = {"X-API-Key": "dev-admin-key"}


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    for k in ("HQ_API_KEYS", "HQ_ENV", "HQ_ENCRYPTION_KEY"):
        monkeypatch.delenv(k, raising=False)
    s = load_settings()
    s.db_path = str(tmp_path / "test.db")
    s.encryption_key = Fernet.generate_key().decode()
    s.model_path = str(ROOT / "models" / "current")
    s.sender_rate_limit_per_min = 1000
    s.moderation_timeout_ms = 10000
    s.api_mode = "full"  # acceptance tests also cover the admin API
    return s


@pytest.fixture()
def client(settings: Settings):
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def rid() -> str:
    return "req_" + uuid.uuid4().hex


@pytest.fixture()
def send(client):
    def _send(text, sender="user_a", recipient="user_b", request_id=None, content_type="chat", headers=SERVICE):
        body = {"request_id": request_id or rid(), "sender_id": sender, "recipient_id": recipient,
                "conversation_id": f"c_{sender}_{recipient}", "text": text, "content_type": content_type, "platform": "android"}
        return client.post("/v1/moderation/check", json=body, headers=headers)
    return _send
