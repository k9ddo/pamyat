"""High-level search service used by the CLI and tests."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from ..index.embedder import Embedder
from ..storage import fetch_messages
from . import fts, vector
from .hybrid import rrf

MODES = ("hybrid", "fts", "semantic")


@dataclass(slots=True)
class SearchHit:
    message: sqlite3.Row
    score: float
    rank: int


@dataclass(slots=True)
class SearchResults:
    hits: list[SearchHit] = field(default_factory=list)
    warning: str | None = None


def _vector_warning(conn: sqlite3.Connection, embedder: Embedder) -> str | None:
    """Check that stored vectors were built with the current embedder."""
    if not vector._has_vectors(conn):
        return "No embeddings yet. Run 'pamyat embed' first."
    stored_dim = vector._stored_dim(conn)
    stored_backend, stored_model = vector.identity(conn)
    backend = embedder.name
    model = getattr(embedder, "model_name", backend)
    if stored_dim is not None and stored_dim != str(embedder.dim):
        return (
            f"Stored embeddings have dimension {stored_dim}, but the current model "
            f"has {embedder.dim}. Run 'pamyat embed --reset' or set PAMYAT_EMBED_MODEL."
        )
    if stored_backend is not None and stored_backend != backend:
        return (
            f"Stored embeddings use backend '{stored_backend}', but the current backend "
            f"is '{backend}'. Run 'pamyat embed --reset' or change PAMYAT_EMBED_BACKEND."
        )
    if stored_model is not None and stored_model != model:
        return (
            f"Stored embeddings use model '{stored_model}', but the current model is "
            f"'{model}'. Run 'pamyat embed --reset' or set PAMYAT_EMBED_MODEL."
        )
    return None


def run_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    k: int = 10,
    mode: str = "hybrid",
    chat_id: str | None = None,
    since: str | None = None,
    until: str | None = None,
    embedder: Embedder | None = None,
) -> SearchResults:
    """Run keyword, semantic, or hybrid search and return ranked messages."""
    if mode not in MODES:
        raise ValueError(
            f"Unknown search mode: {mode!r}. Choose one of: {', '.join(MODES)}"
        )
    if since and until and since > until:
        raise ValueError(f"--since ({since}) must not be after --until ({until}).")
    candidate_limit = max(k * 5, 50)

    fts_ids: list[int] = []
    vec_ids: list[int] = []
    warning: str | None = None

    if mode in ("hybrid", "fts"):
        fts_ids = fts.search(
            conn, query, limit=candidate_limit, chat_id=chat_id, since=since, until=until
        )

    if mode in ("hybrid", "semantic"):
        if embedder is None:
            warning = "Semantic search is disabled: no embedding model is configured."
        else:
            warning = _vector_warning(conn, embedder)
            if warning is None:
                query_vector = embedder.embed([query])[0]
                vec_ids = [
                    message_id
                    for message_id, _distance in vector.search(
                        conn,
                        query_vector,
                        k=candidate_limit,
                        chat_id=chat_id,
                        since=since,
                        until=until,
                    )
                ]

    if mode == "fts":
        combined = rrf(fts_ids, [])
    elif mode == "semantic":
        combined = rrf([], vec_ids)
    else:
        combined = rrf(fts_ids, vec_ids)

    top = combined[:k]
    rows = fetch_messages(conn, [message_id for message_id, _score in top])
    hits = [
        SearchHit(message=rows[message_id], score=score, rank=rank)
        for rank, (message_id, score) in enumerate(top, start=1)
        if message_id in rows
    ]
    return SearchResults(hits=hits, warning=warning)
