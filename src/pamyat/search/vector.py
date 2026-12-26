"""Vector storage and KNN search.

Uses sqlite-vec's ``vec0`` table when the extension is loaded, and a
portable cosine scan over ``message_vectors`` otherwise. Both paths return
``(message_id, distance)`` pairs sorted by distance.
"""

from __future__ import annotations

import math
import sqlite3
import struct
from typing import Sequence

from ..storage import has_vec

META_DIM = "embed_dim"
META_BACKEND = "embed_backend"
META_MODEL = "embed_model"


def pack_vector(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def unpack_vector(blob: bytes) -> tuple[float, ...]:
    return struct.unpack(f"<{len(blob) // 4}f", blob)


def _vec_table_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'vec_messages'"
    ).fetchone()
    return row is not None


def _create_vec_table(conn: sqlite3.Connection, dim: int) -> None:
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_messages USING vec0(embedding float[{dim}])"
    )


def _meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _stored_dim(conn: sqlite3.Connection) -> str | None:
    return _meta(conn, META_DIM)


def identity(conn: sqlite3.Connection) -> tuple[str | None, str | None]:
    """Return the backend name and model name used for stored vectors."""
    return _meta(conn, META_BACKEND), _meta(conn, META_MODEL)


def _has_vectors(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM message_vectors LIMIT 1").fetchone() is not None


def ensure_space(
    conn: sqlite3.Connection,
    dim: int,
    reset: bool = False,
    backend: str | None = None,
    model: str | None = None,
) -> None:
    """Create or validate the embedding space for a model dimension."""
    if reset:
        clear(conn, dim, backend=backend, model=model)
        return
    stored = _stored_dim(conn)
    if stored is not None and stored != str(dim):
        raise RuntimeError(
            f"Embeddings use dimension {stored}, but the current model uses {dim}. "
            "Use another model, or run 'pamyat embed --reset' to rebuild embeddings."
        )
    stored_backend, stored_model = identity(conn)
    if _has_vectors(conn):
        if backend is not None and stored_backend is not None and stored_backend != backend:
            raise RuntimeError(
                f"Embeddings were built with backend '{stored_backend}', but the current "
                f"backend is '{backend}'. Run 'pamyat embed --reset' to rebuild them."
            )
        if model and stored_model is not None and stored_model != model:
            raise RuntimeError(
                f"Embeddings were built with model '{stored_model}', but the current "
                f"model is '{model}'. Run 'pamyat embed --reset' to rebuild them."
            )
    _set_meta(conn, META_DIM, str(dim))
    if backend is not None:
        _set_meta(conn, META_BACKEND, backend)
    if model is not None:
        _set_meta(conn, META_MODEL, model)
    if has_vec(conn) and not _vec_table_exists(conn):
        _create_vec_table(conn, dim)
    conn.commit()


def clear(
    conn: sqlite3.Connection,
    dim: int,
    backend: str | None = None,
    model: str | None = None,
) -> None:
    """Delete all vectors and recreate the vec0 table for ``dim``."""
    conn.execute("DELETE FROM message_vectors")
    conn.execute("DROP TABLE IF EXISTS vec_messages")
    _set_meta(conn, META_DIM, str(dim))
    if backend is not None:
        _set_meta(conn, META_BACKEND, backend)
    if model is not None:
        _set_meta(conn, META_MODEL, model)
    if has_vec(conn):
        _create_vec_table(conn, dim)
    conn.commit()


def add(conn: sqlite3.Connection, message_id: int, vector: Sequence[float]) -> None:
    """Store one embedding in both vector stores when available."""
    blob = pack_vector(vector)
    conn.execute(
        "INSERT INTO message_vectors(message_id, dim, embedding) VALUES (?, ?, ?) "
        "ON CONFLICT(message_id) DO UPDATE SET dim = excluded.dim, embedding = excluded.embedding",
        (message_id, len(vector), blob),
    )
    if has_vec(conn):
        if not _vec_table_exists(conn):
            _create_vec_table(conn, len(vector))
        conn.execute("DELETE FROM vec_messages WHERE rowid = ?", (message_id,))
        conn.execute(
            "INSERT INTO vec_messages(rowid, embedding) VALUES (?, ?)",
            (message_id, blob),
        )


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    return 1.0 - dot / (norm_a * norm_b)


def _filter_ids(
    conn: sqlite3.Connection,
    ids: list[int],
    chat_id: str | None,
    since: str | None,
    until: str | None,
) -> set[int]:
    if not (chat_id or since or until) or not ids:
        return set(ids)
    placeholders = ",".join("?" for _ in ids)
    clauses = [f"id IN ({placeholders})"]
    params: list[object] = [*ids]
    if chat_id:
        clauses.append("chat_id = ?")
        params.append(chat_id)
    if since:
        clauses.append("substr(timestamp, 1, 10) >= ?")
        params.append(since)
    if until:
        clauses.append("substr(timestamp, 1, 10) <= ?")
        params.append(until)
    rows = conn.execute(
        f"SELECT id FROM messages WHERE {' AND '.join(clauses)}",
        params,
    ).fetchall()
    return {row[0] for row in rows}


def search(
    conn: sqlite3.Connection,
    query_vector: Sequence[float],
    k: int = 50,
    chat_id: str | None = None,
    since: str | None = None,
    until: str | None = None,
) -> list[tuple[int, float]]:
    """Find the ``k`` nearest messages to ``query_vector``."""
    has_filter = bool(chat_id or since or until)
    overfetch = k * 5 + 20 if has_filter else k
    if has_vec(conn) and _vec_table_exists(conn):
        rows = conn.execute(
            """
            SELECT rowid, distance FROM vec_messages
            WHERE embedding MATCH ? AND k = ?
            ORDER BY distance
            """,
            (pack_vector(query_vector), overfetch),
        ).fetchall()
        if rows:
            allowed = _filter_ids(conn, [row[0] for row in rows], chat_id, since, until)
            return [
                (row[0], float(row[1]))
                for row in rows
                if row[0] in allowed
            ][:k]

    # Portable fallback: cosine scan in Python.
    if has_filter:
        clauses: list[str] = []
        params: list[object] = []
        if chat_id:
            clauses.append("m.chat_id = ?")
            params.append(chat_id)
        if since:
            clauses.append("substr(m.timestamp, 1, 10) >= ?")
            params.append(since)
        if until:
            clauses.append("substr(m.timestamp, 1, 10) <= ?")
            params.append(until)
        rows = conn.execute(
            f"""
            SELECT v.message_id, v.embedding
            FROM message_vectors v JOIN messages m ON m.id = v.message_id
            WHERE {' AND '.join(clauses)}
            """,
            params,
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT message_id, embedding FROM message_vectors"
        ).fetchall()
    scored = [
        (row[0], _cosine_distance(query_vector, unpack_vector(row[1])))
        for row in rows
    ]
    scored.sort(key=lambda item: item[1])
    return scored[:k]
