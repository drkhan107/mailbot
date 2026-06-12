"""User-facing features: search/chat, status cards, waiting-on boards, digests."""

from email_agent.features.boards import stale_topics, waiting_board
from email_agent.features.chat import (
    ChatAnswer,
    answer_question,
    smart_answer,
    smart_answer_accounts,
)
from email_agent.features.digest import build_digest
from email_agent.features.query import parse_query
from email_agent.features.search import (
    SearchHit,
    candidate_message_ids,
    hybrid_search,
    hybrid_search_accounts,
    resolve_people,
    semantic_search,
)

__all__ = [
    "ChatAnswer",
    "SearchHit",
    "answer_question",
    "build_digest",
    "candidate_message_ids",
    "hybrid_search",
    "hybrid_search_accounts",
    "parse_query",
    "resolve_people",
    "semantic_search",
    "smart_answer",
    "smart_answer_accounts",
    "stale_topics",
    "waiting_board",
]
