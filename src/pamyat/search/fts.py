"""Full-text search with SQLite FTS5 (BM25 ranking)."""

from __future__ import annotations

import sqlite3

from ..textnorm import normalize_arabic, tokenize

# Curated normalized Arabic dialect/spelling groups.
# "ابي" is intentionally excluded because it normalizes identically to "أبي" (my father).
# "إيه" is excluded from the "what" group because it also means "yes", and "هواية"
# is excluded from the "a lot" group because it also means "hobby". Both stay literal.
_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("ابغي", "ودي", "عايز", "اريد"),
    ("اللي", "الذي", "التي"),
    ("الحين", "دلوقتي", "هسع", "الان"),
    ("ليش", "ليه", "لماذا"),
    ("شيء", "شي"),
    ("مسوول", "مسيول"),
    ("كيف", "شلون", "ازاي", "كيفاش"),
    ("اين", "وين", "فين"),
    ("متى", "امتى", "إيمتى", "وقتاش"),
    ("ماذا", "شو", "إيش"),
    ("امس", "امبارح", "البارحة"),
    ("كثير", "وايد", "كتير"),
)

_PHRASE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("وش صار", "ايش صار", "ويش صار", "ماذا حدث", "ماذا حصل"),
    ("كيف حالك", "شو أخبارك", "وش أخبارك", "عامل إيه"),
)


def _build_lookup(groups: tuple[tuple[str, ...], ...]) -> dict[str, tuple[str, ...]]:
    lookup: dict[str, tuple[str, ...]] = {}
    for group in groups:
        normalized = tuple(dict.fromkeys(normalize_arabic(item) for item in group))
        for item in normalized:
            existing = lookup.get(item, ())
            lookup[item] = tuple(dict.fromkeys((*existing, *normalized)))
    return lookup


_TOKEN_SYNONYMS = _build_lookup(_SYNONYM_GROUPS)
_PHRASE_SYNONYMS = _build_lookup(_PHRASE_GROUPS)


def _quote(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def _expand_terms(tokens: list[str]) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        if term not in seen:
            seen.add(term)
            terms.append(term)

    i = 0
    while i < len(tokens):
        matched_phrase = False
        if i + 1 < len(tokens):
            pair = f"{tokens[i]} {tokens[i + 1]}"
            if pair in _PHRASE_SYNONYMS:
                for variant in _PHRASE_SYNONYMS[pair]:
                    add(variant)
                i += 2
                matched_phrase = True
        if matched_phrase:
            continue
        token = tokens[i]
        for variant in _TOKEN_SYNONYMS.get(token, (token,)):
            add(variant)
        i += 1
    return terms


def build_match_query(query: str) -> str | None:
    """Turn a natural query into a safe FTS5 OR query with quoted tokens."""
    tokens = tokenize(query)
    if not tokens:
        return None
    return " OR ".join(_quote(term) for term in _expand_terms(tokens))


def search(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 50,
    chat_id: str | None = None,
    since: str | None = None,
    until: str | None = None,
) -> list[int]:
    """Return matching message ids, best BM25 score first."""
    match = build_match_query(query)
    if match is None:
        return []
    has_filter = bool(chat_id or since or until)
    fetch = limit if not has_filter else max(limit * 5, 200)
    try:
        rows = conn.execute(
            """
            SELECT rowid FROM messages_fts
            WHERE messages_fts MATCH ?
            ORDER BY bm25(messages_fts)
            LIMIT ?
            """,
            (match, fetch),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    ids = [row[0] for row in rows]
    if has_filter and ids:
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
        allowed = {
            row[0]
            for row in conn.execute(
                f"SELECT id FROM messages WHERE {' AND '.join(clauses)}",
                params,
            ).fetchall()
        }
        ids = [message_id for message_id in ids if message_id in allowed]
    return ids[:limit]
