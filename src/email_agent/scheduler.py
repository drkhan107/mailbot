"""Built-in scheduler: run ``refresh`` on an interval and a digest daily.

This is a foreground/blocking loop intended to run as a long-lived process
(``email-agent schedule``). For OS-managed scheduling instead, point Windows Task
Scheduler / cron at ``email-agent refresh`` (and ``email-agent digest``).
"""

from __future__ import annotations

from collections.abc import Callable

from email_agent.config import Settings, get_settings


def run_scheduler(
    settings: Settings | None = None,
    minutes: int | None = None,
    daily_digest_hour: int | None = 8,
    log: Callable[[str], None] = print,
) -> None:
    from apscheduler.schedulers.blocking import BlockingScheduler

    from email_agent.features import build_digest
    from email_agent.db.session import session_scope
    from email_agent.pipeline import refresh

    settings = settings or get_settings()
    interval = minutes or settings.refresh_minutes
    scheduler = BlockingScheduler()

    def _refresh_job() -> None:
        try:
            report = refresh(settings)
            log(
                f"[refresh] +{report.new_messages} new, {report.embedded} embedded, "
                f"{report.threads_enriched} threads enriched, {report.cards_refreshed} cards"
            )
        except Exception as exc:  # noqa: BLE001 - keep the scheduler alive
            log(f"[refresh] failed: {type(exc).__name__}: {exc}")

    def _digest_job() -> None:
        from sqlalchemy import select

        from email_agent.db.models import Account

        try:
            with session_scope(settings) as session:
                for account_id in session.scalars(select(Account.id)).all():
                    build_digest(session, account_id, settings, kind="daily")
            log("[digest] daily digest generated")
        except Exception as exc:  # noqa: BLE001
            log(f"[digest] failed: {type(exc).__name__}: {exc}")

    scheduler.add_job(_refresh_job, "interval", minutes=interval, id="refresh")
    if daily_digest_hour is not None:
        scheduler.add_job(_digest_job, "cron", hour=daily_digest_hour, id="daily_digest")

    log(f"Scheduler started: refresh every {interval} min" +
        (f", daily digest at {daily_digest_hour:02d}:00." if daily_digest_hour is not None else "."))
    _refresh_job()  # run once immediately on start
    scheduler.start()
