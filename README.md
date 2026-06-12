# email_agent — a second brain for your inbox

A provider-agnostic, local-first assistant that sits **beside** your email (it does
not replace your mail client) and keeps an organized, queryable memory of everything
happening across your inbox — organized by **thread → topic/project → status**.

The goal: stop losing track of conversations, projects, and commitments. Ask
"what's the status of X?" and get a living answer, not a pile of emails.

> Status: **Feature-complete (Phases 0–5)** — connectors, ingest, enrichment, topics,
> status cards, involvement, waiting-on boards, ask-your-email chat, digests, a refresh
> pipeline + scheduler, and a web dashboard. Verified live with Gemini; 27 tests green.

## Why it's built this way

Organization is by **content** (thread → topic). **People** are a separate,
cross-cutting dimension, linked to each message with a role (`from`/`to`/`cc`/`bcc`).
That is what lets one sender appear across many topics, and lets the system tell a
*driver* of a project from someone merely **cc'd** on it.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) for environment + dependency management

## Setup

```bash
uv sync            # create the venv and install dependencies
uv run email-agent --help
```

## Quickstart (offline, with bundled sample emails)

```bash
uv run email-agent init-db
uv run email-agent accounts add demo --kind fixture --dir tests/fixtures
uv run email-agent sync demo
uv run email-agent threads     # two threads from the four sample emails
uv run email-agent people      # five people; the owner is flagged
uv run email-agent stats
```

## The full pipeline

After syncing, run enrichment and organization, then use the views. The LLM/embedding
steps use the configured provider (set `EMAIL_AGENT_GEMINI_API_KEY`); embedding falls
back to the offline `hashing` provider so `enrich --no-llm` and `search` work with no key.

```bash
uv run email-agent enrich      # embed messages; summarize threads; extract action items
uv run email-agent organize    # cluster threads into named topics; roll up involvement
uv run email-agent cards        # synthesize a status card per topic

uv run email-agent topics                       # discovered projects
uv run email-agent card "Acme"                  # the living status card for a topic
uv run email-agent involvement                  # who drives each topic vs who's only cc'd
uv run email-agent waiting                      # owed-by-me / owed-to-me boards
uv run email-agent stale                        # topics that have gone quiet
uv run email-agent ask "what's the status of the Acme migration?"   # RAG chat + citations
uv run email-agent digest --kind weekly         # what moved / waiting / quiet
```

### Advanced search

Search and Ask are **hybrid**: hard metadata filters (sender/recipient/cc, date,
attachment, topic) combined with semantic ranking, and names like "Alice" are resolved
to people automatically.

```bash
# explicit filters
uv run email-agent search "budget" --from alice
uv run email-agent search --from dave --has-attachment --since 2026-06-01

# natural language — the question is parsed into the same filters
uv run email-agent ask "what did alice send me last week about the budget?"

# agentic, multi-step investigation (resolves people, searches, reads threads, lists tasks)
uv run email-agent ask --agent "what is outstanding on the Acme migration and who owes what?"
```

For ongoing use, a single command keeps everything current (and is what the scheduler runs):

```bash
uv run email-agent refresh        # sync + embed + re-enrich changed threads + refresh cards
uv run email-agent schedule       # run refresh on an interval + a daily digest (blocking)
```

## Web dashboard

The browser UI lives in the top-level [frontend/](frontend/) folder (FastAPI + Jinja +
HTMX/Tailwind, importing the `email_agent` package for data). Launch it with:

```bash
uv run email-agent web            # http://127.0.0.1:8000  (--port, --reload available)
# or directly: uv run uvicorn app:app --app-dir frontend --reload
```

Pages: dashboard (KPIs, status cards, waiting/stale snapshot), topic detail (status card +
threads + driver/cc-only involvement), people + person pages, the waiting-on boards,
search, and an **Ask** page (hybrid RAG chat with citations + an **Agent** toggle for
multi-step questions).

**Read the actual email:** thread subjects everywhere (topics, search, answer citations)
are clickable — they open an overlay showing the **full thread** (every message with
from/to/cc, date, and body) and **attachment download links**.

Set who *you* are so the system can tell direct vs cc-only involvement (and, later,
"owed by me" vs "owed to me"):

```bash
# .env in the project root, or an environment variable
EMAIL_AGENT_OWNER_EMAILS=you@example.com,you@work.com
```

## Connecting a real mailbox

All connectors share one interface; pick whichever fits the account.

**IMAP/POP** (works with most providers, incl. personal Gmail via an app password):

```bash
uv run email-agent accounts add work --kind imap --host imap.example.com --username you@example.com
uv run email-agent accounts set-secret work    # prompts for password/app-password (stored in OS keyring)
uv run email-agent sync work
```

**Gmail API** — store the OAuth *authorized-user* JSON as the secret:

```bash
uv run email-agent accounts add gmail --kind gmail --address you@gmail.com
uv run email-agent accounts set-secret gmail    # paste the authorized-user token JSON
uv run email-agent sync gmail
```

**Microsoft Graph (Outlook/M365)** — store an OAuth access token as the secret:

```bash
uv run email-agent accounts add outlook --kind graph --address you@org.com
uv run email-agent accounts set-secret outlook  # paste the access token
uv run email-agent sync outlook
```

Secrets are kept in the OS keyring, never in the database. Sync is incremental and
idempotent (re-running only ingests new mail).

### Backfill, refresh, and scheduling

- **First sync = one-time backfill.** A new account fetches only mail newer than
  `EMAIL_AGENT_BACKFILL_DAYS` (default **90**; set `0` for the whole mailbox). After the
  first run a per-account cursor is stored, so later syncs fetch only new/changed mail.
- **Keep current on demand:** `email-agent refresh` runs the whole steady-state pipeline
  in one shot — sync new mail, embed it, re-enrich threads that changed (including new
  replies in old threads), classify new threads into topics, and refresh affected status
  cards. (`organize` is the heavier "rebuild all topics from scratch" operation.)
- **Keep current on a schedule:** `email-agent schedule` runs `refresh` every
  `EMAIL_AGENT_REFRESH_MINUTES` (default 15) and a daily digest, blocking until stopped.
  Or point Windows Task Scheduler / cron at `email-agent refresh`.

A new email in an existing thread automatically attaches to that thread (so it stays
under the right project); `refresh`/`enrich` then re-summarize the thread and refresh its
topic's status card, because the thread changed since it was last summarized.

## Configuration

Settings are read from environment variables (prefix `EMAIL_AGENT_`) or a `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `EMAIL_AGENT_DATA_DIR` | `./data` | DB, vector index, downloaded attachments |
| `EMAIL_AGENT_OWNER_EMAILS` | (none) | Your addresses (comma-separated) |
| `EMAIL_AGENT_LLM_PROVIDER` | `gemini` | LLM backend (LangChain; swappable) |
| `EMAIL_AGENT_GEMINI_API_KEY` | (none) | Needed for Phase 2 enrichment |
| `EMAIL_AGENT_EMBEDDING_PROVIDER` | `hashing` | `gemini` / `local` / `hashing` (offline) |
| `EMAIL_AGENT_VECTOR_STORE` | `numpy` | `turbovec` / `sqlite-vec` / `numpy` (fallback) |
| `EMAIL_AGENT_BACKFILL_DAYS` | `90` | One-time history window on first sync (0 = all) |
| `EMAIL_AGENT_REFRESH_MINUTES` | `15` | Scheduler refresh interval |

## Development

```bash
uv run pytest      # offline test suite (uses tests/fixtures, no network)
```

## Project layout

```
src/email_agent/
  config.py        settings
  db/              SQLAlchemy models + session
  connectors/      MailConnector ABC + fixture/imap/gmail/graph + shared .eml parser
  ingest/          sync, threading, people resolution, attachments
  enrich/          embeddings, vector store, (LLM provider — Phase 2)
  features/        search/chat, waiting-on boards, digests
  pipeline.py      refresh orchestration (sync + incremental enrich)
  scheduler.py     APScheduler loop
  cli.py           command-line interface
frontend/          web dashboard (FastAPI + Jinja + HTMX/Tailwind)
  app.py           routes
  templates/       pages
  static/          css
```

## Roadmap

- [x] **Phase 0** — storage, connector/embedding/vector interfaces, offline fixtures
- [x] **Phase 1** — ingest pipeline (threading, people+roles, attachments); IMAP/Gmail/Graph
- [x] **Phase 2** — vector index + semantic search; LangChain LLM provider; thread summaries;
      owner-aware action-item extraction. Offline-verified (hashing embedder + stub LLM);
      live Gemini path wired (needs a key with quota).
- [x] **Phase 3** — topic clustering + naming; status-card synthesis; involvement roll-ups
      (driver vs cc-only). Verified live with Gemini.
- [x] **Phase 4** — waiting-on boards, stale-thread radar, ask-your-email chat (RAG with
      citations), daily/weekly digests. Verified live.
- [x] **Operations** — one-time backfill window; `refresh` pipeline + built-in scheduler;
      incremental re-enrichment when threads change.
- [x] **Phase 5** — web dashboard + chat UI (in `frontend/`): dashboard, topic, people,
      waiting-on boards, search, and Ask (RAG chat). Launch with `email-agent web`.
- [x] **Advanced search** — hybrid retrieval (sender/recipient/date/attachment/topic
      filters + name resolution + semantic rank), natural-language query understanding,
      an agentic multi-step mode, and an in-UI thread reader with attachment downloads.
```
