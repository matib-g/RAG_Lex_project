import json
import secrets
import threading

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from src.api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    Source,
    UpdateRequest,
    UpdateResponse,
)
from src.utils.config import ADMIN_TOKEN
from src.utils.logger import setup_logger

logger = setup_logger("api_routes")
router = APIRouter()
_update_lock = threading.Lock()


def get_pipeline(request: Request):
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(503, "Usługa nie jest gotowa. Szczegóły: GET /api/v1/health")
    return pipeline


def require_admin(x_admin_token: str = Header("")) -> None:
    """Updating the index is expensive, so it needs a token and is off by default."""
    if not ADMIN_TOKEN:
        raise HTTPException(403, "Aktualizacja przez API jest wyłączona (brak ADMIN_TOKEN)")
    if not secrets.compare_digest(x_admin_token.encode(), ADMIN_TOKEN.encode()):
        raise HTTPException(401, "Nieprawidłowy token")


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        return HealthResponse(
            status="degraded", llm=None, index=None, detail=getattr(request.app.state, "startup_error", None)
        )
    stats = pipeline.retriever.store.stats()
    return HealthResponse(status="ok" if stats["chunks"] else "empty_index", llm=pipeline.llm.name, index=stats)


@router.post("/query", response_model=QueryResponse)
def query(body: QueryRequest, pipeline=Depends(get_pipeline)):
    """Pełna odpowiedź w jednym komunikacie."""
    try:
        answer = pipeline.run(body.query, body.top_k, body.history)
    except Exception:
        logger.exception("Query failed")
        raise HTTPException(500, "Nie udało się przygotować odpowiedzi") from None
    return QueryResponse(
        question=body.query,
        answer=answer.text,
        sources=answer.sources,
        from_cache=answer.from_cache,
        unsupported_numbers=answer.unsupported_numbers,
        timings=answer.timings,
    )


@router.post("/query/stream")
def query_stream(body: QueryRequest, pipeline=Depends(get_pipeline)):
    """Odpowiedź strumieniowana (Server-Sent Events): `sources`, wiele `token`, na końcu `done`."""

    def events():
        try:
            for event in pipeline.stream(body.query, body.top_k, body.history):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception:
            logger.exception("Streaming failed")
            error = {"type": "error", "message": "Nie udało się przygotować odpowiedzi"}
            yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/search", response_model=list[Source])
def search(body: SearchRequest, pipeline=Depends(get_pipeline)):
    """Samo wyszukiwanie przepisów, bez modelu językowego."""
    from src.rag.pipeline import source_dict

    return [source_dict(hit) for hit in pipeline.retriever.search(body.query, body.top_k)]


@router.post("/update", response_model=UpdateResponse, status_code=202, dependencies=[Depends(require_admin)])
def update(body: UpdateRequest, tasks: BackgroundTasks, pipeline=Depends(get_pipeline)):
    """Pobranie i zaindeksowanie brakujących aktów w tle."""
    if not _update_lock.acquire(blocking=False):
        raise HTTPException(409, "Aktualizacja już trwa")

    def task():
        from src.data_ingestion.workflow import run_update

        try:
            retriever = pipeline.retriever
            logger.info(
                "Update: %s", run_update(retriever.store, retriever.embedder, body.publisher, body.year, body.limit)
            )
        except Exception:
            logger.exception("Update failed")
        finally:
            _update_lock.release()

    tasks.add_task(task)
    return UpdateResponse(status="accepted", message="Aktualizacja rozpoczęta w tle")
