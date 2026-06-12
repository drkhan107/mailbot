"""Smoke tests for the web dashboard (frontend/app.py).

No network/LLM: only the pages that don't call Gemini are exercised. Every page
now requires a signed-in user, so tests register one through the real /register
flow (which also exercises session cookies end to end).
"""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"

EMAIL = "me@web.test"
PASSWORD = "test-password-1"


@contextmanager
def make_client(tmp_path, monkeypatch, **env):
    monkeypatch.setenv("EMAIL_AGENT_DATA_DIR", str(tmp_path))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    from email_agent.config import get_settings
    from email_agent.db.session import reset_engine

    get_settings.cache_clear()
    reset_engine()

    if str(FRONTEND) not in sys.path:
        sys.path.insert(0, str(FRONTEND))
    if "app" in sys.modules:
        webapp = importlib.reload(sys.modules["app"])
    else:
        import app as webapp

    from fastapi.testclient import TestClient

    with TestClient(webapp.app) as c:
        yield c

    reset_engine()
    get_settings.cache_clear()


@pytest.fixture
def client(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch) as c:
        yield c


def _register(client, email=EMAIL, password=PASSWORD, name="Me"):
    resp = client.post(
        "/register",
        data={"email": email, "password": password, "display_name": name},
        follow_redirects=False,
    )
    assert resp.status_code == 303, resp.text
    return email


def _ingest_fixtures_for(email):
    """Sync the .eml fixtures into an account owned by the given (web) user."""
    from sqlalchemy import select

    from email_agent.config import get_settings
    from email_agent.connectors.fixture import FixtureConnector
    from email_agent.db.models import Account, Attachment, Thread, User
    from email_agent.db.session import session_scope
    from email_agent.ingest import sync_account

    fixtures = Path(__file__).parent / "fixtures"
    s = get_settings()
    with session_scope(s) as session:
        user = session.scalar(select(User).where(User.email == email))
        acc = Account(
            user_id=user.id, name="t", kind="fixture", config={"directory": str(fixtures)}
        )
        session.add(acc)
        session.flush()
        sync_account(session, acc, FixtureConnector(fixtures), s)
    with session_scope(s) as session:
        tid = session.scalar(
            select(Thread.id).where(Thread.subject_norm == "acme migration kickoff")
        )
        aid = session.scalar(select(Attachment.id))
    return tid, aid


# --- auth gate ---------------------------------------------------------------


def test_anonymous_is_redirected_to_login(client):
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/login"
    # HTMX fragments get a header redirect instead (a 303 would swap the login
    # page into the fragment target).
    resp = client.get("/status", headers={"HX-Request": "true"}, follow_redirects=False)
    assert resp.status_code == 401
    assert resp.headers["hx-redirect"] == "/login"


def test_login_logout_roundtrip(client):
    _register(client)
    client.post("/logout", follow_redirects=False)

    bad = client.post(
        "/login", data={"email": EMAIL, "password": "wrong-password"}, follow_redirects=False
    )
    assert bad.status_code == 401

    good = client.post(
        "/login", data={"email": EMAIL.upper(), "password": PASSWORD}, follow_redirects=False
    )
    assert good.status_code == 303
    assert client.get("/").status_code == 200


# --- pages -------------------------------------------------------------------


def test_dashboard_loads(client):
    _register(client)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "email_agent" in resp.text
    assert "Projects" in resp.text


def test_static_pages_load(client):
    _register(client)
    for path in ("/waiting", "/people", "/ask", "/search", "/settings", "/status"):
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} -> {resp.status_code}"


def test_thread_reader_and_attachment(client):
    """Ingest the fixtures into the signed-in user's account, then read them back."""
    _register(client)
    tid, aid = _ingest_fixtures_for(EMAIL)

    thread = client.get(f"/threads/{tid}")
    assert thread.status_code == 200
    assert "migration plan" in thread.text.lower()      # message body is shown
    assert "notes.txt" in thread.text                    # attachment link present

    att = client.get(f"/attachments/{aid}")
    assert att.status_code == 200
    assert "Migration notes" in att.text                 # file content served


# --- tenant isolation ----------------------------------------------------------


def test_other_users_data_is_invisible(client):
    """A second user must not be able to read the first user's rows by id."""
    _register(client)
    tid, aid = _ingest_fixtures_for(EMAIL)
    client.post("/logout")
    _register(client, email="other@web.test")

    assert client.get("/threads/{}".format(tid)).text == ""          # empty fragment
    att = client.get(f"/attachments/{aid}", follow_redirects=False)
    assert att.status_code == 303                                     # not the file
    resp = client.get("/")
    assert ">0<" in resp.text or "0" in resp.text                     # dashboard not shared

    # And the owner still sees their thread.
    client.post("/logout")
    client.post("/login", data={"email": EMAIL, "password": PASSWORD})
    assert "notes.txt" in client.get(f"/threads/{tid}").text


# --- accounts / settings -------------------------------------------------------


def test_add_account_requires_secret_key(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch) as client:  # no EMAIL_AGENT_SECRET_KEY
        _register(client)
        resp = client.post(
            "/accounts",
            data={"name": "gm", "username": "a@gmail.com", "password": "pw"},
            follow_redirects=False,
        )
        assert resp.status_code == 400
        assert "EMAIL_AGENT_SECRET_KEY" in resp.text


def test_add_account_stores_encrypted_secret(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet

    key = Fernet.generate_key().decode()
    with make_client(tmp_path, monkeypatch, EMAIL_AGENT_SECRET_KEY=key) as client:
        _register(client)
        resp = client.post(
            "/accounts",
            data={"name": "gm", "username": "a@gmail.com", "password": "app-pw"},
            follow_redirects=False,
        )
        assert resp.status_code == 303

        from sqlalchemy import select

        from email_agent.config import get_settings
        from email_agent.connectors import resolve_account_secret
        from email_agent.db.models import Account, Person, User
        from email_agent.db.session import session_scope

        with session_scope(get_settings()) as session:
            acc = session.scalar(select(Account))
            user = session.scalar(select(User).where(User.email == EMAIL))
            assert acc.user_id == user.id
            assert acc.secret_enc and b"app-pw" not in acc.secret_enc   # encrypted at rest
            assert resolve_account_secret(acc) == "app-pw"
            owner = session.scalar(select(Person).where(Person.is_owner))
            assert owner.account_id == acc.id and owner.email == "a@gmail.com"


def test_remove_account_deletes_data_and_is_scoped(client):
    from sqlalchemy import func, select

    from email_agent.config import get_settings
    from email_agent.db.models import Account, Message
    from email_agent.db.session import session_scope

    _register(client)
    _ingest_fixtures_for(EMAIL)
    s = get_settings()
    with session_scope(s) as session:
        acc_id = session.scalar(select(Account.id))
        assert session.scalar(
            select(func.count(Message.id)).where(Message.account_id == acc_id)
        ) > 0

    # The settings page lists the account with a Remove control wired to its id.
    page = client.get("/settings").text
    assert "Remove" in page and f"/accounts/{acc_id}/delete" in page

    # A different user cannot delete it: scoped lookup 404s, so the POST is a no-op.
    client.post("/logout")
    _register(client, email="intruder@web.test")
    client.post(f"/accounts/{acc_id}/delete", follow_redirects=False)
    with session_scope(s) as session:
        assert session.get(Account, acc_id) is not None

    # The owner can, and all of the account's mail goes with it.
    client.post("/logout")
    client.post("/login", data={"email": EMAIL, "password": PASSWORD})
    resp = client.post(f"/accounts/{acc_id}/delete", follow_redirects=False)
    assert resp.status_code == 303
    with session_scope(s) as session:
        assert session.get(Account, acc_id) is None
        assert session.scalar(
            select(func.count(Message.id)).where(Message.account_id == acc_id)
        ) == 0
    assert "No accounts yet" in client.get("/settings").text


def test_registration_can_be_disabled(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch, EMAIL_AGENT_ALLOW_REGISTRATION="false") as client:
        page = client.get("/register", follow_redirects=False)
        assert page.status_code == 303 and page.headers["location"] == "/login"
        resp = client.post(
            "/register",
            data={"email": "x@y.z", "password": "p" * 10},
            follow_redirects=False,
        )
        assert resp.status_code == 403
