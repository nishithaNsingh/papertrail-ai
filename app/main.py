from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.upload import router as upload_router
from app.api.query import router as query_router
from app.core.session import SessionManager
from app.retrieval.embeddings import load_embedding_model
from app.retrieval.reranker import load_reranker_model
from app.generation.answer_generator import load_llm_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load large models once per backend process, not once per uploaded paper.
    app.state.models = {
        "embedding": load_embedding_model(),
        "reranker": load_reranker_model(),
        "llm": load_llm_client(),
    }
    app.state.session_manager = SessionManager()
    yield
    # All sessions are in-memory and disappear when the backend process stops.
    app.state.session_manager = None


app = FastAPI(
    title="PaperTrail AI API",
    description="Session-scoped research paper Q&A using hybrid RAG.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(upload_router)
app.include_router(query_router)


@app.get("/health")
def health():
    return {"status": "ok", "service": "papertrail-ai"}
