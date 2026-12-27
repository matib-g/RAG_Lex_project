"""Wiring of the application components."""

from __future__ import annotations

from src.database.store import LegalStore
from src.models.embedding import EmbeddingModel
from src.models.llm import LlamaModel
from src.rag.pipeline import RAGPipeline
from src.rag.retriever import HybridRetriever
from src.utils.cache import AnswerCache


def build_pipeline(use_cache: bool = True) -> RAGPipeline:
    retriever = HybridRetriever(LegalStore(), EmbeddingModel())
    return RAGPipeline(retriever, LlamaModel(), AnswerCache() if use_cache else None)
