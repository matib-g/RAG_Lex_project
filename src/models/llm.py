"""Local PLLuM model served in-process through llama.cpp."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

from llama_cpp import Llama

from src.utils.config import LLAMA_GGUF_PATH, LLAMA_N_CTX, LLAMA_N_GPU_LAYERS, LLAMA_N_THREADS, MAX_GEN_TOKENS
from src.utils.logger import setup_logger

logger = setup_logger("llm_model")

Message = dict[str, str]


class LlamaModel:
    def __init__(self, model_path: Path = LLAMA_GGUF_PATH, n_ctx: int = LLAMA_N_CTX):
        if not model_path.exists():
            raise FileNotFoundError(f"LLM file not found: {model_path}. See README, section 'Model'.")
        logger.info("Loading LLM from %s", model_path)
        self.name = model_path.stem
        self.n_ctx = n_ctx
        self.llm = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=LLAMA_N_THREADS or None,
            n_gpu_layers=LLAMA_N_GPU_LAYERS,
            n_batch=512,
            verbose=False,
        )
        # A llama.cpp context is not thread-safe, while FastAPI handles requests in threads.
        self._lock = threading.Lock()

    def count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))

    def stream(self, messages: list[Message], max_tokens: int = MAX_GEN_TOKENS) -> Iterator[str]:
        """Yield the answer piece by piece. The chat template stored in the GGUF file is applied."""
        with self._lock:
            for chunk in self.llm.create_chat_completion(
                messages=messages, max_tokens=max_tokens, temperature=0.0, repeat_penalty=1.05, stream=True
            ):
                token = chunk["choices"][0]["delta"].get("content")
                if token:
                    yield token

    def generate(self, messages: list[Message], max_tokens: int = MAX_GEN_TOKENS) -> str:
        return "".join(self.stream(messages, max_tokens)).strip()

    def close(self) -> None:
        self.llm.close()
