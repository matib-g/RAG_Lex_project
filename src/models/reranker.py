"""Cross-encoder that reads the question together with a provision and scores the match."""

from __future__ import annotations

import torch
from sentence_transformers import CrossEncoder

from src.utils.config import RERANKER_MODEL_NAME
from src.utils.logger import setup_logger

logger = setup_logger("reranker")


class Reranker:
    def __init__(self, model_name: str = RERANKER_MODEL_NAME):
        logger.info("Loading reranker: %s", model_name)
        # Raw scores are kept: they order the results and tell off-topic questions apart.
        self.model = CrossEncoder(model_name, max_length=512, activation_fn=torch.nn.Identity())
        if self.model.device.type != "cpu":
            self.model.half()

    def score(self, question: str, passages: list[str]) -> list[float]:
        pairs = [(question, passage) for passage in passages]
        return [float(s) for s in self.model.predict(pairs, batch_size=16, show_progress_bar=False)]
