"""Pydantic schemas for LLM structured outputs.

These are the contracts the LLM must fill. Using structured output (LangChain's
``with_structured_output``) keeps extraction reliable across providers.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ActionItemDraft(BaseModel):
    description: str = Field(description="The concrete task or commitment, one sentence.")
    direction: Literal["owed_by_me", "owed_to_me", "other"] = Field(
        default="other",
        description=(
            "owed_by_me = the mailbox owner committed to do this; "
            "owed_to_me = someone owes the owner; other = between third parties."
        ),
    )
    owner_email: str | None = Field(
        default=None, description="Email of the person responsible, if identifiable."
    )
    due_date: str | None = Field(
        default=None, description="Due date in ISO 8601 (YYYY-MM-DD) if stated, else null."
    )
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ActionItemList(BaseModel):
    items: list[ActionItemDraft] = Field(default_factory=list)


class SearchQuery(BaseModel):
    """Structured form of a natural-language email search request."""

    semantic_text: str | None = Field(
        default=None,
        description="The topic/content to match on (omit people names and dates here).",
    )
    from_names: list[str] = Field(
        default_factory=list, description="Sender names or emails (e.g. ['Alice', 'Mudasir'])."
    )
    to_names: list[str] = Field(default_factory=list, description="Direct-recipient names/emails.")
    cc_names: list[str] = Field(default_factory=list, description="Cc'd names/emails.")
    date_from: str | None = Field(default=None, description="Earliest date, ISO YYYY-MM-DD.")
    date_to: str | None = Field(default=None, description="Latest date, ISO YYYY-MM-DD.")
    has_attachment: bool | None = Field(
        default=None, description="True if the user wants only emails with attachments."
    )
    topic_hint: str | None = Field(
        default=None, description="A project/topic name to restrict to, if mentioned."
    )


class TopicLabel(BaseModel):
    name: str = Field(default="", description="A short, specific topic/project name (3-6 words).")
    description: str | None = Field(
        default=None, description="One sentence describing what this topic covers."
    )


class ClientName(BaseModel):
    """Fallback client/customer identification when no external email domain is present."""

    name: str = Field(
        default="",
        description="The external client/customer/company this thread is about "
        "(e.g. 'Kelly', 'Ingenico'). Empty if it is internal or no clear client.",
    )


class ThreadSummary(BaseModel):
    summary: str = Field(description="2-4 sentence summary of what this thread is about.")
    latest_update: str | None = Field(
        default=None, description="The most recent development in one sentence."
    )
    next_action: str | None = Field(
        default=None, description="The single most important next step, if any."
    )
    open_questions: list[str] = Field(
        default_factory=list, description="Unresolved questions raised in the thread."
    )
