"""email_agent web dashboard (FastAPI + Jinja + HTMX/Tailwind).

This is the entire web UI, kept separate from the backend package. It imports
``email_agent`` for all data access and reuses the same features the CLI uses, so
the dashboard never reimplements logic. Launch with ``email-agent web`` (or
``uv run uvicorn app:app --app-dir frontend``).

Multi-user: every page requires a signed-in user (session cookie) and every query
is scoped to the accounts that user owns — detail lookups go through
``db.scope.get_scoped`` so another tenant's row is indistinguishable from a
missing one.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, or_, select
from starlette.middleware.sessions import SessionMiddleware

from email_agent.auth import (
    authenticate,
    register_user,
    resolve_session_secret,
    secrets_available,
)
from email_agent.config import get_settings
from email_agent.connectors import store_account_secret
from email_agent.db.models import (
    Account,
    ActionDirection,
    ActionItem,
    Attachment,
    Message,
    Participant,
    Person,
    PersonTopicInvolvement,
    Role,
    Thread,
    ThreadTopic,
    Topic,
    User,
)
from email_agent.db.scope import account_filter, get_scoped
from email_agent.db.session import init_db, session_scope
from email_agent.enrich import build_embedding_provider, build_llm_provider
from email_agent.features import smart_answer_accounts, stale_topics, waiting_board

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@asynccontextmanager
async def _lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="email_agent", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
app.add_middleware(
    SessionMiddleware, secret_key=resolve_session_secret(get_settings()), same_site="lax"
)


# --- authentication ----------------------------------------------------------


class LoginRequired(Exception):
    """Raised by ``require_user``; the handler turns it into a redirect."""


@dataclass
class CurrentUser:
    """Session user + the account ids that bound every query this request makes."""

    id: int
    email: str
    display_name: str | None
    account_ids: list[int]


def require_user(request: Request) -> CurrentUser:
    user_id = request.session.get("user_id")
    if user_id is None:
        raise LoginRequired
    with session_scope(get_settings()) as session:
        user = session.get(User, user_id)
        if user is None or not user.is_active:
            request.session.clear()
            raise LoginRequired
        account_ids = list(
            session.scalars(select(Account.id).where(Account.user_id == user.id))
        )
        return CurrentUser(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
            account_ids=account_ids,
        )


@app.exception_handler(LoginRequired)
async def _login_required(request: Request, exc: LoginRequired) -> Response:
    # HTMX needs the redirect as a header — a 303 would be followed transparently
    # and swap the login page *into* the fragment target.
    if request.headers.get("HX-Request"):
        return Response(status_code=401, headers={"HX-Redirect": "/login"})
    return RedirectResponse("/login", status_code=303)


def _start_session(request: Request, user_id: int, email: str) -> RedirectResponse:
    request.session.clear()  # drop any pre-login state (fixation guard)
    request.session["user_id"] = user_id
    request.session["user_email"] = email
    return RedirectResponse("/", status_code=303)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if request.session.get("user_id"):
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse(
        request, "login.html", {"allow_registration": get_settings().allow_registration}
    )


@app.post("/login", response_class=HTMLResponse)
def login_submit(request: Request, email: str = Form(...), password: str = Form(...)):
    s = get_settings()
    with session_scope(s) as session:
        user = authenticate(session, email, password)
        if user is None:
            return templates.TemplateResponse(
                request,
                "login.html",
                {
                    "error": "Invalid email or password.",
                    "email": email,
                    "allow_registration": s.allow_registration,
                },
                status_code=401,
            )
        user_id, user_email = user.id, user.email
    return _start_session(request, user_id, user_email)


@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    if not get_settings().allow_registration:
        return RedirectResponse("/login", status_code=303)
    if request.session.get("user_id"):
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse(request, "register.html", {})


@app.post("/register", response_class=HTMLResponse)
def register_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    display_name: str = Form(""),
):
    s = get_settings()
    if not s.allow_registration:
        return Response("Registration is disabled.", status_code=403)
    with session_scope(s) as session:
        try:
            user = register_user(session, email, password, display_name)
        except ValueError as exc:
            return templates.TemplateResponse(
                request,
                "register.html",
                {"error": str(exc), "email": email, "display_name": display_name},
                status_code=400,
            )
        user_id, user_email = user.id, user.email
    return _start_session(request, user_id, user_email)


@app.post("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


# --- helpers ---------------------------------------------------------------


def _topic_row(session, topic: Topic) -> dict:
    threads = session.scalar(
        select(func.count()).select_from(ThreadTopic).where(ThreadTopic.topic_id == topic.id)
    )
    account = session.get(Account, topic.account_id)
    return {
        "id": topic.id,
        "name": topic.name or "(unnamed)",
        "description": topic.description,
        "threads": threads,
        "mailbox": account.name if account else "",
        "mailbox_address": account.address if account else "",
        "last_activity": topic.last_activity_at.date().isoformat() if topic.last_activity_at else "-",
        "card": topic.card,
    }


def _action_rows(session, items: list[ActionItem]) -> list[dict]:
    rows = []
    for a in items:
        topic = session.get(Topic, a.topic_id) if a.topic_id else None
        person = session.get(Person, a.person_id) if a.person_id else None
        rows.append(
            {
                "description": a.description,
                "topic": topic.name if topic else None,
                "topic_id": a.topic_id,
                "who": person.email if person else None,
                "due": a.due_date.date().isoformat() if a.due_date else None,
            }
        )
    return rows


# --- pages -----------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, user: CurrentUser = Depends(require_user)):
    s = get_settings()
    ids = user.account_ids
    with session_scope(s) as session:
        counts = {
            "messages": session.scalar(
                select(func.count(Message.id)).where(account_filter(Message, ids))
            ),
            "threads": session.scalar(
                select(func.count(Thread.id)).where(account_filter(Thread, ids))
            ),
            "topics": session.scalar(
                select(func.count(Topic.id)).where(account_filter(Topic, ids))
            ),
            "people": session.scalar(
                select(func.count(Person.id)).where(account_filter(Person, ids))
            ),
        }
        topics = [
            _topic_row(session, t)
            for t in session.scalars(
                select(Topic)
                .where(account_filter(Topic, ids))
                .order_by(Topic.last_activity_at.desc())
            )
        ]
        owed_by_me = len(waiting_board(session, ActionDirection.OWED_BY_ME, account_ids=ids))
        owed_to_me = len(waiting_board(session, ActionDirection.OWED_TO_ME, account_ids=ids))
        stale = [{"id": t.id, "name": t.name,
                  "last": t.last_activity_at.date().isoformat() if t.last_activity_at else "never"}
                 for t in stale_topics(session, s, account_ids=ids)]
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "counts": counts,
            "topics": topics,
            "owed_by_me": owed_by_me,
            "owed_to_me": owed_to_me,
            "stale": stale,
        },
    )


@app.get("/topics/{topic_id}", response_class=HTMLResponse)
def topic_detail(request: Request, topic_id: int, user: CurrentUser = Depends(require_user)):
    s = get_settings()
    with session_scope(s) as session:
        topic = get_scoped(session, Topic, topic_id, user.account_ids)
        if topic is None:
            return RedirectResponse("/", status_code=303)
        card = topic.card
        card_data = (
            {
                "summary": card.summary,
                "latest_update": card.latest_update,
                "next_action": card.next_action,
                "open_questions": card.open_questions or [],
            }
            if card
            else None
        )
        def _thread_senders(thread_id: int) -> str:
            rows = session.execute(
                select(Person.display_name, Person.email)
                .join(Participant, Participant.person_id == Person.id)
                .join(Message, Message.id == Participant.message_id)
                .where(Message.thread_id == thread_id, Participant.role == Role.FROM)
                .distinct()
            ).all()
            names = [name or email for name, email in rows]
            return ", ".join(dict.fromkeys(names))  # de-dupe, preserve order

        threads = [
            {
                "id": tt.thread.id,
                "subject": tt.thread.subject or "(no subject)",
                "messages": tt.thread.message_count,
                "last": tt.thread.last_at.date().isoformat() if tt.thread.last_at else "-",
                "summary": tt.thread.summary,
                "senders": _thread_senders(tt.thread.id),
            }
            for tt in topic.threads
        ]
        account = session.get(Account, topic.account_id)
        involvement = [
            {"email": p.email, "role": inv.role.value, "messages": inv.message_count}
            for inv, p in session.execute(
                select(PersonTopicInvolvement, Person)
                .join(Person, Person.id == PersonTopicInvolvement.person_id)
                .where(PersonTopicInvolvement.topic_id == topic_id)
                .order_by(PersonTopicInvolvement.role)
            )
        ]
        ctx = {
            "topic": {
                "id": topic.id,
                "name": topic.name,
                "description": topic.description,
                "client": topic.client,
                "mailbox": account.name if account else "",
                "mailbox_address": account.address if account else "",
            },
            "card": card_data,
            "threads": threads,
            "involvement": involvement,
        }
    return templates.TemplateResponse(request, "topic.html", ctx)


@app.get("/people", response_class=HTMLResponse)
def people(request: Request, user: CurrentUser = Depends(require_user)):
    with session_scope(get_settings()) as session:
        rows = [
            {"id": p.id, "email": p.email, "name": p.display_name or "", "messages": n,
             "owner": p.is_owner}
            for p, n in session.execute(
                select(Person, func.count(func.distinct(Participant.message_id)))
                .outerjoin(Participant, Participant.person_id == Person.id)
                .where(account_filter(Person, user.account_ids))
                .group_by(Person.id)
                .order_by(func.count(func.distinct(Participant.message_id)).desc())
            )
        ]
    return templates.TemplateResponse(request, "people.html", {"people": rows})


@app.get("/people/{person_id}", response_class=HTMLResponse)
def person_detail(request: Request, person_id: int, user: CurrentUser = Depends(require_user)):
    with session_scope(get_settings()) as session:
        person = get_scoped(session, Person, person_id, user.account_ids)
        if person is None:
            return RedirectResponse("/people", status_code=303)
        topics = [
            {"id": t.id, "name": t.name, "role": inv.role.value, "messages": inv.message_count}
            for inv, t in session.execute(
                select(PersonTopicInvolvement, Topic)
                .join(Topic, Topic.id == PersonTopicInvolvement.topic_id)
                .where(PersonTopicInvolvement.person_id == person_id)
                .order_by(PersonTopicInvolvement.role)
            )
        ]
        ctx = {
            "person": {"email": person.email, "name": person.display_name or "",
                       "owner": person.is_owner},
            "topics": topics,
        }
    return templates.TemplateResponse(request, "person.html", ctx)


@app.get("/waiting", response_class=HTMLResponse)
def waiting(request: Request, user: CurrentUser = Depends(require_user)):
    ids = user.account_ids
    with session_scope(get_settings()) as session:
        owed_by_me = _action_rows(
            session, waiting_board(session, ActionDirection.OWED_BY_ME, account_ids=ids)
        )
        owed_to_me = _action_rows(
            session, waiting_board(session, ActionDirection.OWED_TO_ME, account_ids=ids)
        )
    return templates.TemplateResponse(
        request, "waiting.html", {"owed_by_me": owed_by_me, "owed_to_me": owed_to_me}
    )


@app.get("/ask", response_class=HTMLResponse)
def ask_page(request: Request, user: CurrentUser = Depends(require_user)):
    return templates.TemplateResponse(request, "ask.html", {})


@app.post("/ask", response_class=HTMLResponse)
def ask_submit(
    request: Request,
    question: str = Form(...),
    mode: str = Form("smart"),
    user: CurrentUser = Depends(require_user),
):
    s = get_settings()
    ids = user.account_ids
    if mode == "agent":
        from email_agent.features.agent import investigate

        result = investigate(question, s, account_ids=ids)
        return templates.TemplateResponse(
            request, "_answer.html", {"answer": result.answer, "sources": [], "steps": result.steps}
        )

    embedder = build_embedding_provider(s)
    llm = build_llm_provider(s, role="synth")
    with session_scope(s) as session:
        result = smart_answer_accounts(session, question, embedder, llm, ids, k=6, settings=s)
        sources = [
            {"n": i + 1, "subject": m.subject or "(no subject)", "thread_id": m.thread_id,
             "date": m.sent_at.date().isoformat() if m.sent_at else ""}
            for i, m in enumerate(result.sources)
        ]
    return templates.TemplateResponse(
        request, "_answer.html", {"answer": result.answer, "sources": sources, "steps": []}
    )


@app.get("/search", response_class=HTMLResponse)
def search(request: Request, q: str = "", user: CurrentUser = Depends(require_user)):
    from email_agent.enrich.schemas import SearchQuery
    from email_agent.features import hybrid_search_accounts

    s = get_settings()
    hits: list[dict] = []
    if q:
        embedder = build_embedding_provider(s)
        with session_scope(s) as session:
            for h in hybrid_search_accounts(
                session, SearchQuery(semantic_text=q), embedder, user.account_ids,
                k=10, settings=s,
            ):
                hits.append(
                    {
                        "score": round(h.score, 3),
                        "subject": h.message.subject or "(no subject)",
                        "snippet": (h.message.snippet or "")[:120],
                        "thread_id": h.message.thread_id,
                    }
                )
    return templates.TemplateResponse(request, "search.html", {"q": q, "hits": hits})


# --- thread reader + attachments ------------------------------------------


def _thread_view(session, thread: Thread) -> dict:
    messages = []
    for m in thread.messages:  # ordered by sent_at
        parts = session.execute(
            select(Person.email, Participant.role)
            .join(Participant, Participant.person_id == Person.id)
            .where(Participant.message_id == m.id)
        ).all()
        by_role = lambda r: ", ".join(e for e, role in parts if role == r)  # noqa: E731
        messages.append(
            {
                "from": by_role(Role.FROM),
                "to": by_role(Role.TO),
                "cc": by_role(Role.CC),
                "date": m.sent_at.strftime("%Y-%m-%d %H:%M") if m.sent_at else "",
                "body": m.body_text or m.snippet or "(no text)",
                "attachments": [{"id": a.id, "filename": a.filename} for a in m.attachments],
            }
        )
    return {"id": thread.id, "subject": thread.subject or "(no subject)", "messages": messages}


@app.get("/threads/{thread_id}", response_class=HTMLResponse)
def thread_modal(request: Request, thread_id: int, user: CurrentUser = Depends(require_user)):
    with session_scope(get_settings()) as session:
        thread = get_scoped(session, Thread, thread_id, user.account_ids)
        if thread is None:
            return HTMLResponse("")
        view = _thread_view(session, thread)
    return templates.TemplateResponse(request, "_thread.html", {"thread": view})


@app.get("/attachments/{attachment_id}")
def download_attachment(attachment_id: int, user: CurrentUser = Depends(require_user)):
    with session_scope(get_settings()) as session:
        att = get_scoped(session, Attachment, attachment_id, user.account_ids)
        if att is None or not att.stored_path:
            return RedirectResponse("/", status_code=303)
        path, filename, mime = att.stored_path, att.filename, att.mime_type
    return FileResponse(path, filename=filename, media_type=mime)


# --- settings / accounts / background sync ---------------------------------

import threading  # noqa: E402

_job = {"running": False, "ok": True, "message": "Idle."}


def _run_refresh(account_ids: list[int]) -> None:
    from email_agent.pipeline import refresh

    _job.update(running=True, ok=True, message="Working - syncing and processing your inbox...")
    try:
        report = refresh(get_settings(), account_ids=account_ids)
        per_account = (
            "; ".join(
                f"{a.name}: +{a.new_messages} new, {a.embedded} indexed" for a in report.accounts
            )
            or "no accounts connected"
        )
        _job.update(
            running=False,
            ok=True,
            message=(
                f"Done - {report.new_messages} new message(s) across "
                f"{len(report.accounts)} account(s) [{per_account}]; "
                f"{report.threads_enriched} thread(s) processed, "
                f"{report.cards_refreshed} card(s) refreshed."
            ),
        )
    except Exception as exc:  # noqa: BLE001 - surface to the UI
        _job.update(running=False, ok=False, message=f"Failed: {type(exc).__name__}: {exc}")


def _settings_ctx(session, user: CurrentUser, error: str | None = None) -> dict:
    accounts = [
        {
            "id": a.id,
            "name": a.name,
            "kind": a.kind,
            "address": a.address or "",
            "cursor": a.cursor or "-",
            "backfill": (a.config or {}).get("backfill_days", "-"),
        }
        for a in session.scalars(
            select(Account).where(Account.user_id == user.id).order_by(Account.name)
        )
    ]
    return {
        "accounts": accounts,
        "job": _job,
        "error": error,
        "secrets_ready": secrets_available(get_settings()),
    }


@app.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request, user: CurrentUser = Depends(require_user)):
    with session_scope(get_settings()) as session:
        ctx = _settings_ctx(session, user)
    return templates.TemplateResponse(request, "settings.html", ctx)


@app.post("/accounts", response_class=HTMLResponse)
def add_account(
    request: Request,
    name: str = Form(...),
    host: str = Form("imap.gmail.com"),
    username: str = Form(...),
    password: str = Form(...),
    folder: str = Form("INBOX"),
    backfill_days: int = Form(14),
    user: CurrentUser = Depends(require_user),
):
    s = get_settings()
    if not secrets_available(s):
        with session_scope(s) as session:
            ctx = _settings_ctx(
                session, user,
                error="EMAIL_AGENT_SECRET_KEY is not set, so account passwords cannot be "
                      "stored. Generate one with: python -m email_agent.auth.secrets",
            )
        return templates.TemplateResponse(request, "settings.html", ctx, status_code=400)

    with session_scope(s) as session:
        duplicate = session.scalar(
            select(Account).where(
                Account.user_id == user.id,
                or_(Account.name == name, Account.address == username),
            )
        )
        if duplicate is None:
            account = Account(
                user_id=user.id,
                name=name,
                kind="imap",
                address=username,
                config={
                    "host": host,
                    "username": username,
                    "folder": folder,
                    "backfill_days": int(backfill_days),
                },
            )
            # Encrypted at rest in accounts.secret_enc — never the OS keyring
            # (keyring is keyed by account name, which is only unique per user).
            store_account_secret(account, password, s)
            session.add(account)
            session.flush()
            # Flag your own address as this account's owner (powers
            # "owed by me" / direct-vs-cc).
            email = username.strip().lower()
            session.add(
                Person(account_id=account.id, email=email, display_name=username, is_owner=True)
            )
    return RedirectResponse("/settings", status_code=303)


@app.post("/accounts/{account_id}/delete", response_class=HTMLResponse)
def remove_account(
    request: Request, account_id: int, user: CurrentUser = Depends(require_user)
):
    from email_agent.accounts import delete_account

    s = get_settings()
    with session_scope(s) as session:
        # Scope to the user first: another tenant's account id is simply not found
        # (Account is scoped by its own id, so it can't go through account_filter).
        account = session.scalar(
            select(Account).where(Account.id == account_id, Account.id.in_(user.account_ids))
        )
        if account is not None:
            delete_account(session, account.id, s)
    return RedirectResponse("/settings", status_code=303)


@app.post("/refresh", response_class=HTMLResponse)
def trigger_refresh(request: Request, user: CurrentUser = Depends(require_user)):
    if not _job["running"]:
        ids = list(user.account_ids)
        _job.update(running=True, ok=True, message="Started - syncing and processing...")
        threading.Thread(target=_run_refresh, args=(ids,), daemon=True).start()
    return templates.TemplateResponse(request, "_status.html", {"job": _job})


@app.get("/status", response_class=HTMLResponse)
def status(request: Request, user: CurrentUser = Depends(require_user)):
    return templates.TemplateResponse(request, "_status.html", {"job": _job})
