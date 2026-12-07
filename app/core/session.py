from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
import threading
import uuid


@dataclass
class PaperSession:
    session_id: str
    filename: str
    created_at: datetime
    chroma_client: Any
    collection: Any
    chunks: list[dict]
    embedding_model: Any
    reranker_model: Any
    bm25: Any
    llm_client: Any
    conversation: list[dict] = field(default_factory=list)
    last_activity: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class SessionManager:
    """In-memory session registry. Nothing is written to a persistent database."""

    def __init__(self):
        self._sessions: dict[str, PaperSession] = {}
        self._lock = threading.RLock()

    def create(self, **kwargs) -> PaperSession:
        session_id = str(uuid.uuid4())
        session = PaperSession(
            session_id=session_id,
            created_at=datetime.now(timezone.utc),
            **kwargs,
        )
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> PaperSession | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.last_activity = datetime.now(timezone.utc)
            return session

    def delete(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if not session:
            return False

        try:
            session.chroma_client.delete_collection("paper_chunks")
        except Exception:
            pass
        return True

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)
