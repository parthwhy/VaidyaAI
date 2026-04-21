# storage/session_store.py — In-memory session state (no DB for MVP)
import threading
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class SessionState:
    """
    Per-session state accumulated across 30-second audio chunks.
    Keyed by session_id (UUID v4 from the Android app).
    """
    session_id: str
    transcripts: List[str] = field(default_factory=list)           # Per-chunk transcripts
    all_extractions: List[Dict[str, Any]] = field(default_factory=list)  # Per-chunk entity dicts
    context_summary: str = ""                                       # Rolling 2-sentence summary
    entity_registry: List[str] = field(default_factory=list)       # Known drug names, etc.
    chunk_count: int = 0


# Thread-safe global session store
_store: Dict[str, SessionState] = {}
_lock = threading.Lock()


def get_or_create(session_id: str) -> SessionState:
    """Return existing session or create a new one. Thread-safe."""
    with _lock:
        if session_id not in _store:
            _store[session_id] = SessionState(session_id=session_id)
        return _store[session_id]


def get(session_id: str) -> SessionState | None:
    """Return session if it exists, else None."""
    with _lock:
        return _store.get(session_id)


def delete(session_id: str) -> None:
    """Remove a session from store (call after end-session if needed)."""
    with _lock:
        _store.pop(session_id, None)


def active_sessions() -> List[str]:
    """Return list of all active session IDs."""
    with _lock:
        return list(_store.keys())
