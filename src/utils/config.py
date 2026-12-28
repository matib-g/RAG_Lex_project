"""Application settings. Every value can be overridden with an environment variable or .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def get_path_env(key: str, default_relative: str) -> Path:
    path = Path(os.getenv(key) or default_relative)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_env(key: str, default, cast_type: type = str):
    val = os.getenv(key)
    if val is None or val == "":
        return default
    if cast_type is bool:
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return cast_type(val)


# Data
RAW_DATA_DIR = get_path_env("RAW_DATA_DIR", "data/raw_data")
SEJM_API_URL = get_env("SEJM_API_URL", "https://api.sejm.gov.pl/eli/acts")
CHUNK_MAX_CHARS = get_env("CHUNK_MAX_CHARS", 700, int)

# Search index: SQLite (texts, metadata, BM25) and ChromaDB (vectors)
INDEX_DIR = get_path_env("INDEX_DIR", "index")
INDEX_COLLECTION = get_env("INDEX_COLLECTION", "provisions")

# Models
MODELS_DIR = get_path_env("MODELS_DIR", "models")
LLAMA_MODEL_FILENAME = get_env("LLAMA_MODEL_FILENAME", "Llama-PLLuM-8B-chat-Q4_K_M.gguf")
LLAMA_GGUF_PATH = MODELS_DIR / LLAMA_MODEL_FILENAME
EMBEDDING_MODEL_NAME = get_env("EMBEDDING_MODEL_NAME", "sdadas/st-polish-paraphrase-from-distilroberta")
RERANKER_MODEL_NAME = get_env("RERANKER_MODEL_NAME", "sdadas/polish-reranker-base-ranknet")
RERANKER_ENABLED = get_env("RERANKER_ENABLED", True, bool)
RERANK_POOL = int(os.getenv("RERANK_POOL", "60"))  # provisions scored by the reranker

# Generation
LLAMA_N_CTX = get_env("LLAMA_N_CTX", 4096, int)
LLAMA_N_GPU_LAYERS = get_env("LLAMA_N_GPU_LAYERS", -1, int)  # -1 = everything on Metal/CUDA if available
LLAMA_N_THREADS = get_env("LLAMA_N_THREADS", 0, int)  # 0 = let llama.cpp decide
MAX_GEN_TOKENS = get_env("MAX_GEN_TOKENS", 512, int)

# Retrieval
TOP_K_RETRIEVAL = get_env("TOP_K_RETRIEVAL", 5, int)

# Cache (optional, the app works without Redis)
REDIS_URL = get_env("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL = get_env("CACHE_TTL", 3600, int)

# API
ADMIN_TOKEN = get_env("ADMIN_TOKEN", "")  # empty = POST /update is disabled
