import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp()) / "test.db"
os.environ["DATABASE_URL"] = "sqlite:///" + _tmp.as_posix()
os.environ["CARE_LLM"] = "none"
os.environ["ADMIN_EMAIL"] = "admin@test.local"
os.environ["ADMIN_PASSWORD"] = "admin-pass-123"
os.environ["JWT_SECRET"] = "test-secret-test-secret-test-secret-123"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from server.db import SessionLocal, engine  # noqa: E402
from server.main import app  # noqa: E402
from server.models import Base  # noqa: E402
from server.seed import ensure_admin, seed_jobs  # noqa: E402


@pytest.fixture(scope="session")
def client():
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed_jobs(db)
        ensure_admin(db)
    with TestClient(app) as c:
        yield c


def _auth(client, email, password, name="Tester"):
    r = client.post("/api/v1/auth/register", json={"email": email, "password": password, "display_name": name})
    if r.status_code == 409:
        r = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert r.status_code in (200, 201), r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


@pytest.fixture()
def user_headers(client):
    return _auth(client, "user1@test.local", "password-123")


@pytest.fixture()
def user2_headers(client):
    return _auth(client, "user2@test.local", "password-456", "Hai")


@pytest.fixture()
def admin_headers(client):
    r = client.post("/api/v1/auth/login", json={"email": "admin@test.local", "password": "admin-pass-123"})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}
