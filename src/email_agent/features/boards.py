"""Waiting-on boards and stale-thread radar — the 'don't drop the ball' views."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from email_agent.config import Settings, get_settings
from email_agent.db.models import ActionDirection, ActionItem, ActionStatus, Topic
from email_agent.db.scope import AccountIds, account_filter


def waiting_board(
    session: Session,
    direction: ActionDirection,
    include_done: bool = False,
    account_ids: AccountIds | None = None,
) -> list[ActionItem]:
    """Open action items in a given direction, due-soonest first (undated last)."""
    query = select(ActionItem).where(ActionItem.direction == direction)
    if not include_done:
        query = query.where(ActionItem.status == ActionStatus.OPEN)
    if account_ids is not None:
        query = query.where(account_filter(ActionItem, account_ids))
    # NULL due dates sort after dated ones.
    return list(
        session.scalars(query.order_by(ActionItem.due_date.is_(None), ActionItem.due_date))
    )


def stale_topics(
    session: Session,
    settings: Settings | None = None,
    now: datetime | None = None,
    account_ids: AccountIds | None = None,
) -> list[Topic]:
    """Topics with no activity within ``stale_days`` (or never active)."""
    settings = settings or get_settings()
    now = (now or datetime.now(timezone.utc)).replace(tzinfo=None)
    cutoff = now - timedelta(days=settings.stale_days)
    query = select(Topic).where(
        or_(Topic.last_activity_at < cutoff, Topic.last_activity_at.is_(None))
    )
    if account_ids is not None:
        query = query.where(account_filter(Topic, account_ids))
    return list(
        session.scalars(query.order_by(Topic.last_activity_at.is_(None), Topic.last_activity_at))
    )
