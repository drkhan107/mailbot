"""Command-line interface.

The CLI is the primary driver for the backend until the web UI lands (Phase 5).
Commands grow with each phase; Phases 0-1 cover project info, DB init, account
management, sync, and inspection of the ingested data.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table
from sqlalchemy import func, select

from email_agent import __version__
from email_agent.config import get_settings
from email_agent.connectors.fixture import FixtureConnector

app = typer.Typer(
    add_completion=False,
    help="email_agent — a local-first second brain for your inbox.",
    no_args_is_help=True,
)
accounts_app = typer.Typer(help="Manage connected mail accounts.", no_args_is_help=True)
app.add_typer(accounts_app, name="accounts")
console = Console()


# --- general ---------------------------------------------------------------


@app.command()
def version() -> None:
    """Print the version."""
    console.print(f"email_agent {__version__}")


@app.command()
def info() -> None:
    """Show resolved settings and storage locations."""
    s = get_settings()
    table = Table(title="email_agent configuration", show_header=False)
    table.add_row("data_dir", str(s.data_dir.resolve()))
    table.add_row("db_path", str(s.db_path.resolve()))
    table.add_row("llm_provider", s.llm_provider)
    table.add_row("chat_model", s.chat_model)
    table.add_row("embedding_provider", s.embedding_provider)
    table.add_row("vector_store", s.vector_store)
    table.add_row("owner_emails", ", ".join(s.owner_emails) or "(none set)")
    console.print(table)


@app.command("init-db")
def init_db_cmd() -> None:
    """Create the local SQLite database and tables."""
    from email_agent.db.session import init_db

    engine = init_db()
    console.print(f"[green]Initialized database[/green] at {engine.url}")


@app.command("inspect-fixtures")
def inspect_fixtures(
    directory: Path = typer.Argument(..., help="Directory of .eml files"),
) -> None:
    """Parse a directory of .eml files and print a summary (no DB writes)."""
    table = Table(title=f"Parsed messages in {directory}")
    table.add_column("from")
    table.add_column("subject")
    table.add_column("to/cc")
    table.add_column("att", justify="right")
    count = 0
    for msg in FixtureConnector(directory).fetch():
        count += 1
        sender = msg.sender.email if msg.sender else "?"
        recipients = ", ".join(a.email for a in (msg.to + msg.cc))
        table.add_row(sender, msg.subject or "(no subject)", recipients, str(len(msg.attachments)))
    console.print(table)
    console.print(f"[bold]{count}[/bold] message(s) parsed.")


# --- accounts --------------------------------------------------------------


@accounts_app.command("add")
def accounts_add(
    name: str = typer.Argument(..., help="Unique account name"),
    kind: str = typer.Option(..., help="fixture | imap"),
    address: str = typer.Option(None, help="Email address for this account"),
    directory: Path = typer.Option(None, "--dir", help="[fixture] directory of .eml files"),
    host: str = typer.Option(None, help="[imap] server host"),
    username: str = typer.Option(None, help="[imap] login username"),
    folder: str = typer.Option("INBOX", help="[imap] folder/mailbox"),
    port: int = typer.Option(993, help="[imap] port"),
    no_ssl: bool = typer.Option(False, "--no-ssl", help="[imap] disable SSL"),
    user_email: str = typer.Option(
        None, "--user", help="Owning user (defaults to the sole/local user)"
    ),
) -> None:
    """Register a mail account. Secrets are stored separately via 'set-secret'."""
    from email_agent.db.models import Account
    from email_agent.db.session import init_db, session_scope

    init_db()
    if kind == "fixture":
        if not directory:
            raise typer.BadParameter("--dir is required for kind=fixture")
        config = {"directory": str(directory)}
    elif kind == "imap":
        if not host or not (username or address):
            raise typer.BadParameter("--host and --username (or --address) required for imap")
        config = {
            "host": host,
            "username": username or address,
            "folder": folder,
            "port": port,
            "use_ssl": not no_ssl,
        }
    else:
        raise typer.BadParameter("kind must be 'fixture' or 'imap'")

    from email_agent.auth import resolve_cli_user

    with session_scope() as session:
        try:
            user = resolve_cli_user(session, user_email)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if session.scalar(
            select(Account).where(Account.user_id == user.id, Account.name == name)
        ):
            raise typer.BadParameter(f"Account '{name}' already exists")
        session.add(
            Account(user_id=user.id, name=name, kind=kind, address=address, config=config)
        )
    console.print(f"[green]Added account[/green] '{name}' ({kind}) for {user.email}")
    if kind == "imap":
        console.print(f"Next: [bold]email-agent accounts set-secret {name}[/bold]")


@accounts_app.command("set-secret")
def accounts_set_secret(
    name: str = typer.Argument(..., help="Account name"),
    password: str = typer.Option(
        ..., prompt=True, hide_input=True, help="Password / app password / token"
    ),
    user_email: str = typer.Option(
        None, "--user", help="Owning user (disambiguates same-named accounts)"
    ),
) -> None:
    """Store an account's password/token encrypted in the database.

    Requires EMAIL_AGENT_SECRET_KEY; falls back to the legacy OS keyring when unset.
    """
    from email_agent.auth import secrets_available
    from email_agent.db.models import Account
    from email_agent.db.session import init_db, session_scope

    init_db()
    if not secrets_available():
        # Legacy path: keyed by account name only, so it cannot tell two users'
        # same-named accounts apart — kept only for keyless local setups.
        import keyring

        from email_agent.connectors import KEYRING_SERVICE

        keyring.set_password(KEYRING_SERVICE, name, password)
        console.print(
            "[yellow]EMAIL_AGENT_SECRET_KEY is not set[/yellow] — stored in the OS keyring "
            "instead. Generate a key with: python -m email_agent.auth.secrets"
        )
        return

    from email_agent.auth import resolve_cli_user
    from email_agent.connectors import store_account_secret

    with session_scope() as session:
        query = select(Account).where(Account.name == name)
        if user_email:
            user = resolve_cli_user(session, user_email)
            query = query.where(Account.user_id == user.id)
        matches = list(session.scalars(query))
        if not matches:
            raise typer.BadParameter(f"No account named '{name}'")
        if len(matches) > 1:
            raise typer.BadParameter(
                f"Several users have an account named '{name}' — pass --user EMAIL"
            )
        store_account_secret(matches[0], password)
    console.print(f"[green]Stored secret[/green] for '{name}' (encrypted in the database)")


@accounts_app.command("list")
def accounts_list() -> None:
    """List registered accounts."""
    from email_agent.db.models import Account
    from email_agent.db.session import init_db, session_scope

    init_db()
    table = Table(title="Accounts")
    table.add_column("name")
    table.add_column("kind")
    table.add_column("address")
    table.add_column("cursor")
    with session_scope() as session:
        for acc in session.scalars(select(Account).order_by(Account.name)):
            table.add_row(acc.name, acc.kind, acc.address or "", acc.cursor or "-")
    console.print(table)


@accounts_app.command("remove")
def accounts_remove(
    name: str = typer.Argument(..., help="Account name to remove"),
    user_email: str = typer.Option(
        None, "--user", help="Owning user (disambiguates same-named accounts)"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt"),
) -> None:
    """Permanently delete an account and ALL its data (emails, embeddings, etc.)."""
    from email_agent.accounts import delete_account
    from email_agent.auth import resolve_cli_user
    from email_agent.db.models import Account
    from email_agent.db.session import init_db, session_scope

    init_db()
    with session_scope() as session:
        query = select(Account).where(Account.name == name)
        if user_email:
            user = resolve_cli_user(session, user_email)
            query = query.where(Account.user_id == user.id)
        matches = list(session.scalars(query))
        if not matches:
            raise typer.BadParameter(f"No account named '{name}'")
        if len(matches) > 1:
            raise typer.BadParameter(
                f"Several users have an account named '{name}' — pass --user EMAIL"
            )
        account = matches[0]
        if not yes:
            typer.confirm(
                f"Delete account '{account.name}' and all its emails, embeddings, "
                f"attachments and topics? This cannot be undone.",
                abort=True,
            )
        delete_account(session, account.id, get_settings())
    console.print(f"[green]Removed account[/green] '{name}' and all its data.")


# --- sync + inspection -----------------------------------------------------


@app.command()
def sync(
    name: str = typer.Argument(None, help="Account name (default: all accounts)"),
    limit: int = typer.Option(None, help="Max messages to ingest this run"),
) -> None:
    """Pull new mail from one or all accounts into the local store."""
    from email_agent.connectors import connector_from_account
    from email_agent.db.models import Account
    from email_agent.db.session import init_db, session_scope
    from email_agent.ingest import sync_account

    init_db()
    with session_scope() as session:
        query = select(Account)
        if name:
            query = query.where(Account.name == name)
        accounts = list(session.scalars(query))
        if not accounts:
            console.print("[yellow]No matching accounts.[/yellow]")
            raise typer.Exit(code=1)
        for acc in accounts:
            connector = connector_from_account(acc, get_settings())
            stats = sync_account(session, acc, connector, limit=limit)
            console.print(
                f"[bold]{acc.name}[/bold]: +{stats.new} new, {stats.skipped} skipped "
                f"(cursor={stats.cursor})"
            )


@app.command()
def stats() -> None:
    """Show counts of stored messages, threads, and people."""
    from email_agent.db.models import Message, Person, Thread
    from email_agent.db.session import init_db, session_scope

    init_db()
    with session_scope() as session:
        table = Table(title="Store stats", show_header=False)
        table.add_row("messages", str(session.scalar(select(func.count(Message.id)))))
        table.add_row("threads", str(session.scalar(select(func.count(Thread.id)))))
        table.add_row("people", str(session.scalar(select(func.count(Person.id)))))
        console.print(table)


@app.command()
def threads() -> None:
    """List stored threads with subject, message count, and last activity."""
    from email_agent.db.models import Thread
    from email_agent.db.session import init_db, session_scope

    init_db()
    table = Table(title="Threads")
    table.add_column("id", justify="right")
    table.add_column("subject")
    table.add_column("msgs", justify="right")
    table.add_column("last activity")
    with session_scope() as session:
        for t in session.scalars(select(Thread).order_by(Thread.last_at.desc())):
            table.add_row(
                str(t.id),
                (t.subject or "(no subject)")[:60],
                str(t.message_count),
                t.last_at.isoformat() if t.last_at else "-",
            )
    console.print(table)


@app.command()
def people() -> None:
    """List people and how many messages they participate in."""
    from email_agent.db.models import Participant, Person
    from email_agent.db.session import init_db, session_scope

    init_db()
    table = Table(title="People")
    table.add_column("email")
    table.add_column("name")
    table.add_column("messages", justify="right")
    table.add_column("owner")
    with session_scope() as session:
        rows = session.execute(
            select(Person, func.count(func.distinct(Participant.message_id)))
            .outerjoin(Participant, Participant.person_id == Person.id)
            .group_by(Person.id)
            .order_by(func.count(func.distinct(Participant.message_id)).desc())
        ).all()
        for person, msg_count in rows:
            table.add_row(
                person.email,
                person.display_name or "",
                str(msg_count),
                "yes" if person.is_owner else "",
            )
    console.print(table)


@app.command()
def enrich(
    no_llm: bool = typer.Option(False, "--no-llm", help="Only embed; skip LLM summarize/extract"),
) -> None:
    """Embed messages and (unless --no-llm) summarize threads + extract action items."""
    from sqlalchemy import select as _select

    from email_agent.db.models import Thread
    from email_agent.db.session import init_db, session_scope
    from email_agent.enrich import (
        build_embedding_provider,
        build_llm_provider,
        build_vector_store,
        extract_thread_actions,
        index_messages,
        summarize_thread,
    )

    from email_agent.db.models import Account

    s = get_settings()
    init_db()
    embedder = build_embedding_provider(s)
    with session_scope() as session:
        embedded = 0
        for account_id in session.scalars(_select(Account.id)).all():
            store = build_vector_store("messages", account_id, s, dim=embedder.ensure_dim())
            embedded += index_messages(session, embedder, store, account_id)
        console.print(f"[green]Embedded[/green] {embedded} message(s) "
                      f"(provider={s.embedding_provider}, dim={embedder.dim})")
        if no_llm:
            return
        llm = build_llm_provider(s, role="chat")
        ok = fail = 0
        from email_agent.pipeline import clear_thread_actions, threads_needing_enrichment

        for thread in threads_needing_enrichment(session):
            try:
                summarize_thread(session, thread, llm)
                clear_thread_actions(session, thread)
                extract_thread_actions(session, thread, llm, s)
                ok += 1
            except Exception as exc:  # noqa: BLE001 - report and continue
                fail += 1
                console.print(f"[yellow]thread {thread.id}: {type(exc).__name__}: {exc}[/yellow]")
        console.print(f"[green]LLM-enriched[/green] {ok} thread(s); {fail} failed")


@app.command()
def search(
    query: str = typer.Argument("", help="Content to match (semantic)"),
    sender: str = typer.Option(None, "--from", help="Filter by sender name/email"),
    to: str = typer.Option(None, "--to", help="Filter by recipient name/email"),
    cc: str = typer.Option(None, "--cc", help="Filter by cc'd name/email"),
    since: str = typer.Option(None, help="On/after YYYY-MM-DD"),
    until: str = typer.Option(None, help="On/before YYYY-MM-DD"),
    has_attachment: bool = typer.Option(False, "--has-attachment", help="Only with attachments"),
    topic: str = typer.Option(None, help="Restrict to a topic name"),
    k: int = typer.Option(10, help="Max results"),
) -> None:
    """Hybrid search: content and/or sender/recipient/date/attachment/topic filters.

    Names like 'Alice' are resolved to people automatically. Examples:
      search "budget" --from alice
      search --from dave --has-attachment --since 2026-06-01
    """
    from email_agent.db.models import Account
    from email_agent.db.session import init_db, session_scope
    from email_agent.enrich import build_embedding_provider
    from email_agent.enrich.schemas import SearchQuery
    from email_agent.enrich.textutil import message_sender
    from email_agent.features import hybrid_search_accounts

    s = get_settings()
    init_db()
    q = SearchQuery(
        semantic_text=query or None,
        from_names=[sender] if sender else [],
        to_names=[to] if to else [],
        cc_names=[cc] if cc else [],
        date_from=since,
        date_to=until,
        has_attachment=True if has_attachment else None,
        topic_hint=topic,
    )
    embedder = build_embedding_provider(s)
    table = Table(title="Search results")
    table.add_column("score", justify="right")
    table.add_column("from")
    table.add_column("subject")
    table.add_column("date")
    with session_scope() as session:
        account_ids = list(session.scalars(select(Account.id)))
        for hit in hybrid_search_accounts(session, q, embedder, account_ids, k=k, settings=s):
            m = hit.message
            table.add_row(
                f"{hit.score:.3f}",
                message_sender(session, m)[:22],
                (m.subject or "(no subject)")[:40],
                m.sent_at.date().isoformat() if m.sent_at else "",
            )
    console.print(table)


@app.command()
def summaries() -> None:
    """Show generated thread summaries."""
    from email_agent.db.models import Thread
    from email_agent.db.session import init_db, session_scope

    init_db()
    table = Table(title="Thread summaries")
    table.add_column("thread")
    table.add_column("summary")
    with session_scope() as session:
        for t in session.scalars(select(Thread).order_by(Thread.last_at.desc())):
            table.add_row((t.subject or "(no subject)")[:35], (t.summary or "—")[:90])
    console.print(table)


@app.command()
def actions(direction: str = typer.Option(None, help="Filter: owed_by_me | owed_to_me")) -> None:
    """Show extracted action items (the 'waiting on' raw material)."""
    from email_agent.db.models import ActionDirection, ActionItem, Person
    from email_agent.db.session import init_db, session_scope

    init_db()
    table = Table(title="Action items")
    table.add_column("direction")
    table.add_column("who")
    table.add_column("description")
    table.add_column("due")
    with session_scope() as session:
        query = select(ActionItem)
        if direction:
            query = query.where(ActionItem.direction == ActionDirection(direction))
        for a in session.scalars(query.order_by(ActionItem.direction)):
            who = ""
            if a.person_id:
                p = session.get(Person, a.person_id)
                who = p.email if p else ""
            table.add_row(
                a.direction.value,
                who,
                (a.description or "")[:55],
                a.due_date.date().isoformat() if a.due_date else "",
            )
    console.print(table)


@app.command()
def organize() -> None:
    """Cluster threads into topics, name them, and recompute involvement.

    Re-runs from scratch: existing topics/cards/involvement are rebuilt.
    """
    from sqlalchemy import delete, update

    from email_agent.db.models import (
        Account,
        ActionItem,
        PersonTopicInvolvement,
        StatusCard,
        ThreadTopic,
        Topic,
    )
    from email_agent.db.session import init_db, session_scope
    from email_agent.enrich import (
        bootstrap_topics,
        build_embedding_provider,
        build_llm_provider,
        link_action_items_to_topics,
        recompute_involvement,
    )

    s = get_settings()
    init_db()
    embedder = build_embedding_provider(s)
    llm = build_llm_provider(s, role="chat")
    with session_scope() as session:
        # Unlink action items from their topics first: topic_id is a FK, and the
        # links are derived (link_action_items_to_topics recomputes them below), so
        # leaving them set would make DELETE FROM topics fail under enforced FKs.
        session.execute(update(ActionItem).values(topic_id=None))
        for model in (PersonTopicInvolvement, StatusCard, ThreadTopic, Topic):
            session.execute(delete(model))
        session.flush()
        topic_count = involvement = linked = 0
        for account_id in session.scalars(select(Account.id)).all():
            # Clear the account's topics centroid index for a clean re-cluster.
            for suffix in (".ids.json", ".vec.npy"):
                f = (s.account_vector_dir(account_id) / "topics").with_suffix(suffix)
                if f.exists():
                    f.unlink()
            topic_count += len(bootstrap_topics(session, embedder, llm, account_id, s))
            involvement += recompute_involvement(session, account_id)
            linked += link_action_items_to_topics(session, account_id)
    console.print(
        f"[green]Organized[/green] into {topic_count} topic(s); "
        f"{involvement} involvement row(s); {linked} action item(s) linked."
    )


@app.command()
def topics() -> None:
    """List discovered topics."""
    from email_agent.db.models import ThreadTopic, Topic
    from email_agent.db.session import init_db, session_scope

    init_db()
    table = Table(title="Topics")
    table.add_column("id", justify="right")
    table.add_column("name")
    table.add_column("threads", justify="right")
    table.add_column("last activity")
    with session_scope() as session:
        for t in session.scalars(select(Topic).order_by(Topic.last_activity_at.desc())):
            n = session.scalar(
                select(func.count()).select_from(ThreadTopic).where(ThreadTopic.topic_id == t.id)
            )
            table.add_row(
                str(t.id),
                (t.name or "(unnamed)")[:40],
                str(n),
                t.last_activity_at.date().isoformat() if t.last_activity_at else "-",
            )
    console.print(table)


@app.command()
def cards() -> None:
    """Synthesize a status card for every topic."""
    from email_agent.db.models import Topic
    from email_agent.db.session import init_db, session_scope
    from email_agent.enrich import build_llm_provider, synthesize_card

    s = get_settings()
    init_db()
    llm = build_llm_provider(s, role="synth")
    ok = fail = 0
    with session_scope() as session:
        for topic in session.scalars(select(Topic)):
            try:
                synthesize_card(session, topic, llm)
                ok += 1
            except Exception as exc:  # noqa: BLE001 - report and continue
                fail += 1
                console.print(f"[yellow]topic {topic.id}: {type(exc).__name__}: {exc}[/yellow]")
    console.print(f"[green]Synthesized[/green] {ok} card(s); {fail} failed")


@app.command()
def card(name: str = typer.Argument(..., help="Topic id or name fragment")) -> None:
    """Show the status card for a topic."""
    from rich.panel import Panel

    from email_agent.db.models import Topic
    from email_agent.db.session import init_db, session_scope

    init_db()
    with session_scope() as session:
        query = select(Topic)
        topic = (
            session.get(Topic, int(name))
            if name.isdigit()
            else session.scalars(query.where(Topic.name.ilike(f"%{name}%"))).first()
        )
        if topic is None:
            console.print("[yellow]No matching topic.[/yellow]")
            raise typer.Exit(1)
        c = topic.card
        if c is None:
            console.print(f"[yellow]No card yet for '{topic.name}'. Run 'cards'.[/yellow]")
            raise typer.Exit(1)
        lines = [
            f"[bold]Summary:[/bold] {c.summary or '-'}",
            f"[bold]Latest update:[/bold] {c.latest_update or '-'}",
            f"[bold]Next action:[/bold] {c.next_action or '-'}",
            "[bold]Open questions:[/bold]",
        ]
        questions = c.open_questions or []
        lines.extend(f"  - {q}" for q in questions) if questions else lines.append("  (none)")
        console.print(Panel("\n".join(lines), title=f"Topic: {topic.name}"))


@app.command()
def involvement(topic: str = typer.Argument(None, help="Topic id or name fragment")) -> None:
    """Show who drives each topic vs who's only cc'd."""
    from email_agent.db.models import Person, PersonTopicInvolvement, Topic
    from email_agent.db.session import init_db, session_scope

    init_db()
    table = Table(title="Involvement")
    table.add_column("topic")
    table.add_column("person")
    table.add_column("role")
    table.add_column("msgs", justify="right")
    with session_scope() as session:
        query = (
            select(PersonTopicInvolvement, Person, Topic)
            .join(Person, Person.id == PersonTopicInvolvement.person_id)
            .join(Topic, Topic.id == PersonTopicInvolvement.topic_id)
        )
        if topic:
            if topic.isdigit():
                query = query.where(Topic.id == int(topic))
            else:
                query = query.where(Topic.name.ilike(f"%{topic}%"))
        for inv, person, top in session.execute(query.order_by(Topic.id, PersonTopicInvolvement.role)):
            table.add_row(top.name[:25], person.email, inv.role.value, str(inv.message_count))
    console.print(table)


@app.command()
def waiting() -> None:
    """Show the two waiting-on boards: owed by me, and owed to me."""
    from email_agent.db.models import ActionDirection, Person, Topic
    from email_agent.db.session import init_db, session_scope
    from email_agent.features import waiting_board

    init_db()

    def render(title: str, direction: ActionDirection) -> Table:
        table = Table(title=title)
        table.add_column("description")
        table.add_column("topic")
        table.add_column("who")
        table.add_column("due")
        with session_scope() as session:
            for a in waiting_board(session, direction):
                topic = session.get(Topic, a.topic_id) if a.topic_id else None
                who = session.get(Person, a.person_id).email if a.person_id else ""
                table.add_row(
                    (a.description or "")[:50],
                    (topic.name if topic else "-")[:25],
                    who,
                    a.due_date.date().isoformat() if a.due_date else "",
                )
        return table

    console.print(render("Owed by me", ActionDirection.OWED_BY_ME))
    console.print(render("Owed to me", ActionDirection.OWED_TO_ME))


@app.command()
def stale() -> None:
    """List topics that have gone quiet (no activity within the stale window)."""
    from email_agent.db.session import init_db, session_scope
    from email_agent.features import stale_topics

    s = get_settings()
    init_db()
    table = Table(title=f"Gone quiet (> {s.stale_days} days)")
    table.add_column("topic")
    table.add_column("last activity")
    with session_scope() as session:
        for t in stale_topics(session, s):
            table.add_row(
                t.name[:40], t.last_activity_at.date().isoformat() if t.last_activity_at else "never"
            )
    console.print(table)


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your question about your email"),
    k: int = typer.Option(6, help="How many emails to retrieve as context"),
    agent: bool = typer.Option(False, "--agent", help="Multi-step agentic investigation"),
) -> None:
    """Ask a question; answered from your email with citations.

    Understands sender/recipient/date/attachment filters in the question
    ("what did alice send me last week about the budget?"). Use --agent for
    open-ended, multi-step questions.
    """
    from rich.panel import Panel

    from email_agent.db.models import Account
    from email_agent.db.session import init_db, session_scope
    from email_agent.enrich import build_embedding_provider, build_llm_provider
    from email_agent.features import smart_answer_accounts

    s = get_settings()
    init_db()

    if agent:
        from email_agent.features.agent import investigate

        result = investigate(question, s)
        console.print(Panel(result.answer, title="Answer (agent)"))
        if result.steps:
            console.print("[dim]Steps taken:[/dim]")
            for step in result.steps:
                console.print(f"  - {step}")
        return

    embedder = build_embedding_provider(s)
    llm = build_llm_provider(s, role="synth")
    with session_scope() as session:
        account_ids = list(session.scalars(select(Account.id)))
        result = smart_answer_accounts(
            session, question, embedder, llm, account_ids, k=k, settings=s
        )
        console.print(Panel(result.answer, title="Answer"))
        if result.sources:
            table = Table(title="Sources")
            table.add_column("#", justify="right")
            table.add_column("subject")
            table.add_column("date")
            for i, m in enumerate(result.sources, start=1):
                table.add_row(
                    str(i),
                    (m.subject or "(no subject)")[:45],
                    m.sent_at.date().isoformat() if m.sent_at else "",
                )
            console.print(table)


@app.command()
def digest(kind: str = typer.Option("daily", help="daily | weekly")) -> None:
    """Generate and store a digest of what moved, what's waiting, what's quiet."""
    from email_agent.db.models import Account
    from email_agent.db.session import init_db, session_scope
    from email_agent.features import build_digest

    s = get_settings()
    init_db()
    with session_scope() as session:
        for account in session.scalars(select(Account).order_by(Account.name)):
            d = build_digest(session, account.id, s, kind=kind)
            console.rule(f"[bold]{account.name}[/bold]")
            console.print(d.content)


@app.command()
def refresh() -> None:
    """One-shot steady-state update: sync new mail, embed, re-enrich changed threads,
    classify new threads into topics, and refresh affected status cards."""
    from email_agent.db.session import init_db
    from email_agent.pipeline import refresh as run_refresh

    init_db()
    report = run_refresh(get_settings())
    per_account = (
        "; ".join(f"{a.name}: +{a.new_messages} new, {a.embedded} indexed" for a in report.accounts)
        or "no accounts"
    )
    console.print(
        f"[green]Refreshed[/green] {report.new_messages} new across "
        f"{len(report.accounts)} account(s) [{per_account}]; "
        f"{report.embedded} embedded; {report.threads_enriched} thread(s) re-enriched; "
        f"{report.cards_refreshed} card(s) refreshed."
    )


@app.command()
def schedule(
    minutes: int = typer.Option(None, help="Refresh interval (default: config refresh_minutes)"),
    digest_hour: int = typer.Option(8, help="Hour of day for the daily digest (0-23); -1 to disable"),
) -> None:
    """Run continuously: refresh on an interval and generate a daily digest.

    Blocks until interrupted. For OS-managed scheduling, point Task Scheduler/cron
    at 'email-agent refresh' instead.
    """
    from email_agent.db.session import init_db
    from email_agent.scheduler import run_scheduler

    init_db()
    try:
        run_scheduler(
            get_settings(),
            minutes=minutes,
            daily_digest_hour=None if digest_hour < 0 else digest_hour,
            log=lambda m: console.print(m),
        )
    except (KeyboardInterrupt, SystemExit):
        console.print("Scheduler stopped.")


@app.command()
def web(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    reload: bool = typer.Option(False, help="Auto-reload on code changes (dev)"),
) -> None:
    """Launch the web dashboard (served from the frontend/ folder)."""
    import os
    import sys

    import uvicorn

    import email_agent
    from email_agent.db.session import init_db

    frontend_dir = Path(email_agent.__file__).resolve().parents[2] / "frontend"
    if not (frontend_dir / "app.py").exists():
        console.print(f"[red]frontend/app.py not found at {frontend_dir}[/red]")
        raise typer.Exit(1)

    # Make frontend/app.py importable (also for uvicorn's reload subprocess).
    sys.path.insert(0, str(frontend_dir))
    os.environ["PYTHONPATH"] = str(frontend_dir) + os.pathsep + os.environ.get("PYTHONPATH", "")
    init_db()
    console.print(f"Dashboard: http://{host}:{port}  (Ctrl+C to stop)")
    uvicorn.run("app:app", host=host, port=port, reload=reload)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
