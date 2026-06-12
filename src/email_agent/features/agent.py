"""Agentic, multi-step email investigation (feedback item C).

For open-ended questions ("what did Mudasir promise me across all projects, and is
anything overdue?"), a single retrieval isn't enough. Here the LLM is given tools —
resolve people, search email (with filters), read a full thread, list action items —
and reasons over several steps, calling tools as needed before answering.

Uses LangChain tool-calling; requires a live tool-calling model (Gemini). The tool
functions themselves are plain and unit-testable offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from email_agent.config import Settings, get_settings
from email_agent.db.models import ActionDirection, ActionStatus
from email_agent.db.scope import AccountIds, get_scoped
from email_agent.db.session import session_scope
from email_agent.enrich import build_embedding_provider
from email_agent.enrich.schemas import SearchQuery
from email_agent.enrich.textutil import render_thread
from email_agent.features.boards import waiting_board
from email_agent.features.search import hybrid_search_accounts, resolve_people

_SYSTEM = (
    "You are an assistant that investigates the user's email to answer their question. "
    "Use the tools to resolve people by name, search email with filters, read full "
    "threads, and list outstanding action items. Take as many steps as needed, then give "
    "a concise answer grounded in what you found, citing email subjects. If you cannot "
    "find something, say so."
)


@dataclass
class AgentResult:
    answer: str
    steps: list[str] = field(default_factory=list)


# --- tool implementations (plain functions, unit-testable) -----------------


def tool_find_people(settings: Settings, name: str, account_ids: AccountIds | None = None) -> str:
    with session_scope(settings) as session:
        people = resolve_people(session, name, account_ids)
        if not people:
            return f"No people match '{name}'."
        return "\n".join(f"- {p.display_name or '(no name)'} <{p.email}>" for p in people)


def tool_search_emails(
    settings,
    embedder,
    account_ids: AccountIds,
    query: str = "",
    sender: str = "",
    recipient: str = "",
    cc: str = "",
    since: str = "",
    until: str = "",
    has_attachment: bool = False,
    topic: str = "",
    k: int = 8,
) -> str:
    q = SearchQuery(
        semantic_text=query or None,
        from_names=[sender] if sender else [],
        to_names=[recipient] if recipient else [],
        cc_names=[cc] if cc else [],
        date_from=since or None,
        date_to=until or None,
        has_attachment=True if has_attachment else None,
        topic_hint=topic or None,
    )
    with session_scope(settings) as session:
        hits = hybrid_search_accounts(session, q, embedder, account_ids, k=k, settings=settings)
        if not hits:
            return "No matching emails."
        lines = []
        for h in hits:
            m = h.message
            when = m.sent_at.date().isoformat() if m.sent_at else "?"
            lines.append(
                f"[msg {m.id} | thread {m.thread_id} | {when}] {m.subject} :: "
                f"{(m.snippet or '')[:120]}"
            )
        return "\n".join(lines)


def tool_read_thread(settings, thread_id: int, account_ids: AccountIds | None = None) -> str:
    from email_agent.db.models import Thread

    with session_scope(settings) as session:
        if account_ids is not None:
            thread = get_scoped(session, Thread, thread_id, account_ids)
        else:
            thread = session.get(Thread, thread_id)
        if thread is None:
            return f"No thread {thread_id}."
        return render_thread(session, thread, max_chars=6000)


def tool_list_action_items(settings, direction: str = "", account_ids: AccountIds | None = None) -> str:
    dir_map = {
        "owed_by_me": ActionDirection.OWED_BY_ME,
        "owed_to_me": ActionDirection.OWED_TO_ME,
    }
    with session_scope(settings) as session:
        out = []
        for d in [dir_map[direction]] if direction in dir_map else list(ActionDirection):
            for a in waiting_board(session, d, account_ids=account_ids):
                due = f" (due {a.due_date.date().isoformat()})" if a.due_date else ""
                out.append(f"[{d.value}] {a.description}{due}")
        return "\n".join(out) if out else "No open action items."


# --- the agent -------------------------------------------------------------


def investigate(
    question: str,
    settings: Settings | None = None,
    max_steps: int = 6,
    account_ids: AccountIds | None = None,
) -> AgentResult:
    """Manual tool-calling loop (provider-stable: uses bind_tools + core messages,
    not LangChain's volatile high-level agent helpers).

    ``account_ids`` confines every tool to those accounts; when omitted (CLI,
    single-user), every account in the database is searchable."""
    settings = settings or get_settings()
    embedder = build_embedding_provider(settings)
    if account_ids is None:
        from sqlalchemy import select

        from email_agent.db.models import Account

        with session_scope(settings) as session:
            account_ids = list(session.scalars(select(Account.id)))

    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from langchain_core.tools import StructuredTool
    from langchain_google_genai import ChatGoogleGenerativeAI

    from email_agent.enrich.llm import _content_text

    def find_people(name: str) -> str:
        """Resolve a person by name fragment (e.g. 'Alice') to matching emails."""
        return tool_find_people(settings, name, account_ids)

    def search_emails(
        query: str = "",
        sender: str = "",
        recipient: str = "",
        cc: str = "",
        since: str = "",
        until: str = "",
        has_attachment: bool = False,
        topic: str = "",
    ) -> str:
        """Search email by content and/or filters (names ok; dates YYYY-MM-DD).
        Returns matches with their msg and thread ids."""
        return tool_search_emails(
            settings, embedder, account_ids, query, sender, recipient, cc, since, until,
            has_attachment, topic
        )

    def read_thread(thread_id: int) -> str:
        """Read the full text of a thread by its numeric id."""
        return tool_read_thread(settings, int(thread_id), account_ids)

    def list_action_items(direction: str = "") -> str:
        """List open action items. direction: 'owed_by_me' | 'owed_to_me' | '' (all)."""
        return tool_list_action_items(settings, direction, account_ids)

    tools = [StructuredTool.from_function(f) for f in
             (find_people, search_emails, read_thread, list_action_items)]
    by_name = {t.name: t for t in tools}

    chat = ChatGoogleGenerativeAI(
        model=settings.synth_model, google_api_key=settings.gemini_api_key, temperature=0.0
    ).bind_tools(tools)

    messages = [SystemMessage(content=_SYSTEM), HumanMessage(content=question)]
    steps: list[str] = []
    for _ in range(max_steps):
        ai = chat.invoke(messages)
        messages.append(ai)
        tool_calls = getattr(ai, "tool_calls", None) or []
        if not tool_calls:
            return AgentResult(answer=_content_text(ai.content), steps=steps)
        for call in tool_calls:
            tool = by_name.get(call["name"])
            try:
                observation = tool.invoke(call["args"]) if tool else f"Unknown tool {call['name']}"
            except Exception as exc:  # noqa: BLE001 - report to the model and continue
                observation = f"Error: {type(exc).__name__}: {exc}"
            steps.append(f"{call['name']}({call['args']}) -> {str(observation)[:160]}")
            messages.append(ToolMessage(content=str(observation), tool_call_id=call["id"]))

    # Ran out of steps — ask for a final answer with what we have.
    final = chat.invoke(messages + [HumanMessage(content="Give your best final answer now.")])
    return AgentResult(answer=_content_text(final.content), steps=steps)
