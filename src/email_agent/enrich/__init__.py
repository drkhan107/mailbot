"""Enrichment layer: embeddings, vector store, and the LLM provider.

Phase 0 ships dependency-free fallbacks (a deterministic hashing embedder and a
NumPy vector store) so the whole pipeline runs offline. Phase 2 plugs in Gemini
Embedding 2 + TurboVec and the LangChain-backed LLM provider behind the same
interfaces.
"""

from email_agent.enrich.embeddings import (
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    HashingEmbeddingProvider,
    build_embedding_provider,
)
from email_agent.enrich.extract import extract_thread_actions, link_action_items_to_topics
from email_agent.enrich.indexer import index_messages
from email_agent.enrich.involvement import recompute_involvement
from email_agent.enrich.llm import (
    GeminiLLMProvider,
    LLMProvider,
    StubLLMProvider,
    build_llm_provider,
)
from email_agent.enrich.status_cards import synthesize_card
from email_agent.enrich.summarize import summarize_thread
from email_agent.enrich.topics import bootstrap_topics, classify_thread
from email_agent.enrich.vectorstore import (
    NumpyVectorStore,
    VectorStore,
    build_vector_store,
)

__all__ = [
    "EmbeddingProvider",
    "GeminiEmbeddingProvider",
    "GeminiLLMProvider",
    "HashingEmbeddingProvider",
    "LLMProvider",
    "NumpyVectorStore",
    "StubLLMProvider",
    "VectorStore",
    "bootstrap_topics",
    "build_embedding_provider",
    "build_llm_provider",
    "build_vector_store",
    "classify_thread",
    "extract_thread_actions",
    "index_messages",
    "link_action_items_to_topics",
    "recompute_involvement",
    "summarize_thread",
    "synthesize_card",
]
