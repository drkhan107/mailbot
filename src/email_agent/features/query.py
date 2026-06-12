"""Turn a natural-language request into a structured ``SearchQuery`` via the LLM."""

from __future__ import annotations

from email_agent.enrich.llm import LLMProvider
from email_agent.enrich.schemas import SearchQuery

_SYSTEM = (
    "Extract structured search parameters from a request about the user's email. "
    "Put people's names or addresses in from_names/to_names/cc_names (do NOT invent "
    "email addresses — names are fine). Put any date range in date_from/date_to (ISO "
    "YYYY-MM-DD). Set has_attachment only if the user clearly wants attachments. "
    "semantic_text is the remaining topic/content to match — exclude the names and dates. "
    "Leave fields empty when not mentioned."
)


def parse_query(llm: LLMProvider, question: str) -> SearchQuery:
    try:
        return llm.extract(SearchQuery, _SYSTEM, question)
    except Exception:
        # If parsing fails, fall back to treating the whole question as semantic text.
        return SearchQuery(semantic_text=question)
