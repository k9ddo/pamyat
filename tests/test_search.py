from datetime import datetime

import pytest

from pamyat.index.embedder import HashingEmbedder
from pamyat.index.indexer import embed_pending, index_file
from pamyat.models import Message
from pamyat.search import fts, vector
from pamyat.search.hybrid import rrf
from pamyat.search.service import run_search
from pamyat.storage import connect, insert_message, stats


@pytest.fixture
def db(tmp_path):
    conn = connect(tmp_path / "test.db")
    yield conn
    conn.close()


def _add(conn, sender, text, hour=9, chat="c"):
    insert_message(
        conn,
        Message("whatsapp", chat, sender, datetime(2024, 1, 15, hour, 0), text),
    )


def test_fts_normalizes_arabic(db):
    _add(db, "أحمد", "اتفقنا على موعدُ السفر يوم الخميس")
    _add(db, "سارة", "سأجهز قائمة المهام")
    db.commit()

    ids = fts.search(db, "موعد السفر")
    assert len(ids) == 1
    row = db.execute("SELECT text FROM messages WHERE id = ?", (ids[0],)).fetchone()
    assert "الخميس" in row["text"]
    # Alef variant matches the normalized sender column.
    assert fts.search(db, "احمد")
    assert fts.search(db, "!!!") == []


def test_index_file_dedupes_and_searches(tmp_path):
    chat = tmp_path / "chat.txt"
    chat.write_text(
        "15/01/2024, 09:12 - أحمد: اتفقنا على موعد السفر يوم الخميس\n"
        "15/01/2024, 09:15 - سارة: سأرسل التقرير مساءً\n",
        encoding="utf-8",
    )
    conn = connect(tmp_path / "x.db")
    try:
        first = index_file(conn, chat)
        assert first.imported == 2
        assert first.duplicates == 0
        second = index_file(conn, chat)
        assert second.imported == 0
        assert second.duplicates == 2
        assert stats(conn)["messages"] == 2

        results = run_search(conn, "موعد السفر", k=5)
        assert results.hits
        assert "موعد السفر" in results.hits[0].message["text"]
        assert results.warning is not None
    finally:
        conn.close()


def test_embed_and_hybrid_search(db, embedder):
    _add(db, "أحمد", "اتفقنا على موعد السفر يوم الخميس")
    _add(db, "خالد", "تقرير المشروع جاهز للمراجعة")
    db.commit()

    count = embed_pending(db, embedder)
    assert count == 2
    assert stats(db)["embedded"] == 2
    assert embed_pending(db, embedder) == 0

    results = run_search(db, "موعد السفر", k=5, embedder=embedder)
    assert results.warning is None
    assert "موعد السفر" in results.hits[0].message["text"]

    semantic = run_search(db, "موعد السفر", mode="semantic", embedder=embedder)
    assert semantic.hits
    assert "موعد السفر" in semantic.hits[0].message["text"]

    kws = fts.search(db, "السفر")
    vec = [message_id for message_id, _ in vector.search(db, embedder.embed(["السفر"])[0])]
    assert rrf(kws, vec)[0][0] in {hit.message["id"] for hit in results.hits}


class DummyEmbedder:
    name = "dummy"
    model_name = "dummy"
    dim = 8

    def embed(self, texts):
        return [[1.0] + [0.0] * 7 for _ in texts]


def test_dimension_mismatch_is_reported(db, embedder):
    _add(db, "أحمد", "رسالة تجريبية")
    db.commit()
    embed_pending(db, embedder)

    with pytest.raises(RuntimeError):
        embed_pending(db, DummyEmbedder())

    results = run_search(db, "رسالة", mode="semantic", embedder=DummyEmbedder())
    assert results.hits == []
    assert results.warning is not None
    assert "dimension" in results.warning


def test_embed_pending_reset_uses_new_dimension(db, embedder):
    _add(db, "أحمد", "رسالة تجريبية")
    db.commit()
    embed_pending(db, embedder)
    assert embed_pending(db, DummyEmbedder(), reset=True) == 1
    assert vector._stored_dim(db) == "8"


def test_rrf_merges_rankings():
    merged = rrf([1, 2], [2, 3])
    assert merged[0][0] == 2
    assert {message_id for message_id, _ in merged} == {1, 2, 3}
    scores = dict(merged)
    assert scores[2] > scores[1]
    assert scores[1] > scores[3]


def test_hash_embedder_is_deterministic():
    emb = HashingEmbedder()
    first = emb.embed(["مرحبا بالعالم"])[0]
    second = emb.embed(["مرحبا بالعالم"])[0]
    other = emb.embed(["شيء آخر تماما"])[0]
    assert first == second
    assert len(first) == 384
    assert abs(sum(x * x for x in first) - 1.0) < 1e-6
    assert first != other


def test_fts_expands_dialect_and_spelling_variants(db):
    _add(db, "أحمد", "أريد مراجعة التقرير")
    _add(db, "سارة", "ماذا حدث في الاجتماع")
    _add(db, "خالد", "صار الوقت متأخرا")
    _add(db, "منى", "لا أعرف لماذا تأخر")
    _add(db, "عمر", "هو مسؤول عن النشر")
    db.commit()

    # Single-word dialect expansion matches standard form.
    want_ids = fts.search(db, "ابغى")
    assert len(want_ids) == 1
    # Phrase expansion matches equivalent phrase, not standalone "صار".
    what_ids = fts.search(db, "وش صار")
    assert len(what_ids) == 1
    row = db.execute("SELECT text FROM messages WHERE id = ?", (what_ids[0],)).fetchone()
    assert "ماذا حدث" in row["text"]
    # "ابي" must NOT expand to "أريد".
    assert fts.search(db, "ابي") == []
    # Other curated single-word and hamza variants match.
    assert len(fts.search(db, "ليش")) == 1
    assert len(fts.search(db, "مسئول")) == 1


def test_fts_expands_additional_arabic_dialect_variants(db):
    _add(db, "أحمد", "أين الاجتماع")
    _add(db, "سارة", "متى الموعد")
    _add(db, "خالد", "وصل أمس")
    _add(db, "منى", "شكرا كثير")
    _add(db, "عمر", "كيف حالك اليوم")
    _add(db, "ليلى", "ماذا تريد")
    _add(db, "هند", "إيه أنا جاهز")
    _add(db, "ياسر", "عندي هواية الرسم")
    db.commit()

    # Each dialect form expands to the single message with its standard equivalent.
    for query in (
        "شلون",
        "ازاي",
        "كيفاش",
        "وين",
        "فين",
        "امتى",
        "إيمتى",
        "وقتاش",
        "شو",
        "إيش",
        "ماذا",
        "امبارح",
        "البارحة",
        "وايد",
        "كتير",
    ):
        assert len(fts.search(db, query)) == 1, query

    for query in ("كيف حالك", "شو أخبارك", "وش أخبارك", "عامل إيه"):
        assert len(fts.search(db, query)) == 1, query

    # "إيه" ("yes") and "هواية" ("hobby") stay literal and do not expand.
    assert len(fts.search(db, "إيه")) == 1
    assert len(fts.search(db, "هواية")) == 1


def test_search_date_range_filters_all_modes(db, embedder):
    for day, text in (
        (1, "رحلة مبكرة"),
        (10, "رحلة وسطى"),
        (20, "رحلة متأخرة"),
    ):
        insert_message(
            db,
            Message("whatsapp", "c", "أحمد", datetime(2024, 5, day, 12, 0), text),
        )
    db.commit()
    embed_pending(db, embedder)

    for mode in ("fts", "semantic", "hybrid"):
        res = run_search(
            db, "رحلة", mode=mode, since="2024-05-01", until="2024-05-10", embedder=embedder
        )
        texts = {hit.message["text"] for hit in res.hits}
        assert texts == {"رحلة مبكرة", "رحلة وسطى"}

        single = run_search(
            db, "رحلة", mode=mode, since="2024-05-20", until="2024-05-20", embedder=embedder
        )
        assert {hit.message["text"] for hit in single.hits} == {"رحلة متأخرة"}

    with pytest.raises(ValueError, match="after"):
        run_search(db, "رحلة", since="2024-05-20", until="2024-05-01")

