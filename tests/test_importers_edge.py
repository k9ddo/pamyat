import json
from datetime import datetime

from pamyat.importers import detect_platform, iter_messages


def test_whatsapp_ios_arabic_markers_with_seconds(tmp_path):
    path = tmp_path / "ios_arabic.txt"
    path.write_text(
        "[18/04/2024، 07:15:42 ص] ليلى: صباح الخير\n"
        "[18/04/2024، 09:05:11 م] كريم: مساء النور\n",
        encoding="utf-8",
    )
    messages = list(iter_messages(path))
    assert len(messages) == 2
    assert messages[0].timestamp == datetime(2024, 4, 18, 7, 15, 42)
    assert messages[0].sender == "ليلى"
    assert messages[1].timestamp == datetime(2024, 4, 18, 21, 5, 11)
    assert messages[1].sender == "كريم"


def test_whatsapp_multiline_and_trailing_blank_lines(tmp_path):
    path = tmp_path / "multiline.txt"
    path.write_text(
        "20/05/2024, 14:10 - Nora: First line\n"
        "second plain line\n"
        "third plain line\n"
        "\n"
        "\n",
        encoding="utf-8",
    )
    messages = list(iter_messages(path))
    assert len(messages) == 1
    assert messages[0].text == "First line\nsecond plain line\nthird plain line"


def test_whatsapp_system_lines_flush_previous_message(tmp_path):
    path = tmp_path / "system.txt"
    path.write_text(
        "20/05/2024, 10:00 - Messages and calls are end-to-end encrypted.\n"
        "20/05/2024, 10:01 - Omar: hello\n"
        "20/05/2024, 10:02 - Omar changed the subject to Weekend\n"
        "20/05/2024, 10:03 - Lina: sounds good\n",
        encoding="utf-8",
    )
    messages = list(iter_messages(path))
    assert [(m.sender, m.text) for m in messages] == [
        ("Omar", "hello"),
        ("Lina", "sounds good"),
    ]


def test_telegram_text_parts_and_interleaved_service_message(tmp_path):
    payload = {
        "name": "Study Group",
        "messages": [
            {
                "type": "message",
                "date": "2024-06-01T09:00:00",
                "from": "Rami",
                "text": "Opening note",
            },
            {
                "type": "service",
                "date": "2024-06-01T09:01:00",
                "from": "Rami",
                "text": "pinned a message",
            },
            {
                "type": "message",
                "date": "2024-06-01T09:02:00",
                "from": "Salma",
                "text": [
                    "Read ",
                    {"type": "bold", "text": "chapter 3"},
                    " tonight",
                ],
            },
        ],
    }
    path = tmp_path / "tg.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    messages = list(iter_messages(path))
    assert len(messages) == 2
    assert messages[0].text == "Opening note"
    assert messages[1].sender == "Salma"
    assert messages[1].text == "Read chapter 3 tonight"


def test_discord_reply_empty_content_and_nickname_fallback(tmp_path):
    payload = {
        "guild": {"id": "1", "name": "Demo"},
        "channel": {"id": "2", "type": "GuildTextChat", "name": "notes"},
        "messages": [
            {
                "id": "10",
                "type": "Reply",
                "timestamp": "2024-06-02T12:00:00Z",
                "author": {"id": "20", "name": "tarek", "nickname": ""},
                "content": "",
                "attachments": [{"fileName": "photo.png"}],
                "embeds": [],
            },
            {
                "id": "11",
                "type": "Reply",
                "timestamp": "2024-06-02T12:01:00Z",
                "author": {"id": "20", "name": "tarek", "nickname": ""},
                "content": "Here is the summary",
                "attachments": [],
                "embeds": [],
            },
        ],
    }
    path = tmp_path / "discord_edge.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    messages = list(iter_messages(path))
    assert len(messages) == 1
    assert messages[0].sender == "tarek"
    assert messages[0].text == "Here is the summary"


def test_signal_edge_cases(tmp_path):
    path = tmp_path / "signal_edge.txt"
    path.write_text(
        "\n"
        "\n"
        "[2024-06-03,   08:15:30] You joined the group\n"
        "[2024-06-03,   08:16:00] Youssef: Note: meet at 10:00 sharp\n"
        "[2024-06-03,  08:17:00] Timer updated\n"
        "[2024-06-03,  08:18:00] Huda: Got it: see you there\n",
        encoding="utf-8",
    )
    messages = list(iter_messages(path))
    assert len(messages) == 2
    assert messages[0].sender == "Youssef"
    assert messages[0].timestamp == datetime(2024, 6, 3, 8, 16, 0)
    assert messages[0].text == "Note: meet at 10:00 sharp"
    assert messages[1].sender == "Huda"
    assert messages[1].timestamp == datetime(2024, 6, 3, 8, 18, 0)
    assert messages[1].text == "Got it: see you there"


def test_detect_platform_for_signal_and_whatsapp_variants(tmp_path):
    signal_file = tmp_path / "signal.txt"
    signal_file.write_text(
        "[2024-06-03, 08:16:00] Youssef: hi\n",
        encoding="utf-8",
    )
    android_file = tmp_path / "android.txt"
    android_file.write_text(
        "03/06/2024, 08:16 - Youssef: hi\n",
        encoding="utf-8",
    )
    ios_file = tmp_path / "ios.txt"
    ios_file.write_text(
        "[03/06/2024، 08:16:00 ص] Youssef: hi\n",
        encoding="utf-8",
    )

    assert detect_platform(signal_file) == "signal"
    assert detect_platform(android_file) == "whatsapp"
    assert detect_platform(ios_file) == "whatsapp"
