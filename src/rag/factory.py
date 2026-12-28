"""Wiring of the application components."""

from __future__ import annotations

from src.database.store import LegalStore
from src.models.embedding import EmbeddingModel
from src.models.llm import LlamaModel
from src.models.reranker import Reranker
from src.rag.pipeline import RAGPipeline
from src.rag.retriever import HybridRetriever
from src.utils.cache import AnswerCache
from src.utils.config import RERANKER_ENABLED


def build_retriever() -> HybridRetriever:
    return HybridRetriever(LegalStore(), EmbeddingModel(), Reranker() if RERANKER_ENABLED else None)


def build_pipeline(use_cache: bool = True) -> RAGPipeline:
    return RAGPipeline(build_retriever(), LlamaModel(), AnswerCache() if use_cache else None)
