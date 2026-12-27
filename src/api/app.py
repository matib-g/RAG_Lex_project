from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from src.api.routes import router
from src.utils.logger import setup_logger

logger = setup_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Heavy imports and model loading happen here, so tests can import the app cheaply.
    app.state.pipeline = None
    app.state.startup_error = None
    try:
        from src.rag.factory import build_pipeline

        app.state.pipeline = build_pipeline()
        logger.info("Pipeline ready: %s", app.state.pipeline.retriever.store.stats())
    except Exception as exc:
        # Keep serving /health, which then tells what is wrong.
        logger.exception("Pipeline failed to start")
        app.state.startup_error = f"{type(exc).__name__}: {exc}"
    yield
    if app.state.pipeline:
        app.state.pipeline.llm.close()
        app.state.pipeline.retriever.store.close()


app = FastAPI(
    title="RAG Lex API",
    description="Pytania i odpowiedzi na podstawie aktów prawnych z Dziennika Ustaw",
    version="2.0.0",
    lifespan=lifespan,
)
app.include_router(router, prefix="/api/v1")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")
