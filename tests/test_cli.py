import json

from typer.testing import CliRunner

from pamyat.cli import app

runner = CliRunner()


def test_cli_import_embed_search(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMYAT_EMBED_BACKEND", "hash")
    chat = tmp_path / "chat.txt"
    chat.write_text(
        "15/01/2024, 09:12 - أحمد: اتفقنا على موعد السفر يوم الخميس\n"
        "15/01/2024, 09:15 - سارة: سأرسل التقرير مساءً\n",
        encoding="utf-8",
    )
    db = tmp_path / "p.db"

    result = runner.invoke(app, ["--db", str(db), "import", str(chat)])
    assert result.exit_code == 0, result.output
    assert "2" in result.output

    result = runner.invoke(app, ["--db", str(db), "embed"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(app, ["--db", str(db), "search", "موعد السفر", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["results"]
    assert "موعد السفر" in data["results"][0]["text"]
    assert data["warning"] is None

    result = runner.invoke(app, ["--db", str(db), "chats", "--json"])
    assert result.exit_code == 0, result.output
    chats = json.loads(result.output)
    assert chats[0]["messages"] == 2


def test_cli_search_rejects_unknown_mode(tmp_path):
    db = tmp_path / "p.db"
    result = runner.invoke(app, ["--db", str(db), "search", "test", "--mode", "magic"])
    assert result.exit_code == 1


def test_cli_search_prints_bracketed_text(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMYAT_EMBED_BACKEND", "hash")
    chat = tmp_path / "chat.txt"
    chat.write_text(
        "15/01/2024, 09:12 - أحمد: [صورة] التقرير جاهز للمراجعة\n", encoding="utf-8"
    )
    db = tmp_path / "p.db"
    assert runner.invoke(app, ["--db", str(db), "import", str(chat)]).exit_code == 0
    result = runner.invoke(app, ["--db", str(db), "search", "التقرير", "--mode", "fts"])
    assert result.exit_code == 0, result.output
    assert "[صورة]" in result.output


def test_cli_demo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PAMYAT_EMBED_BACKEND", "hash")
    result = runner.invoke(app, ["demo"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "pamyat-demo.db").exists()
    assert "موعد السفر" in result.output


def test_cli_export_one_chat(tmp_path):
    chat = tmp_path / "chat.txt"
    chat.write_text(
        "15/01/2024, 09:15 - Sara: أتفقنا [details]\n"
        "15/01/2024, 09:12 - Ahmed: First message\n",
        encoding="utf-8",
    )
    other = tmp_path / "other.txt"
    other.write_text("15/01/2024, 09:11 - Ahmed: unrelated chat\n", encoding="utf-8")
    args = ["--db", str(tmp_path / "p.db")]
    for path, name in [(chat, "Team"), (other, "Other")]:
        result = runner.invoke(app, [*args, "import", str(path), "--chat", name])
        assert result.exit_code == 0, result.output

    result = runner.invoke(app, [*args, "export", "--chat", "Team", "--format", "json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["chat"] == "Team"
    assert [m["sender"] for m in report["messages"]] == ["Ahmed", "Sara"]
    assert report["messages"][1]["text"] == "أتفقنا [details]"
    assert report["messages"][0]["timestamp"] == "2024-01-15T09:12:00"
    assert report["messages"][0]["platform"] == "whatsapp"
    assert "source_file" not in report["messages"][0]

    for options in ([], ["--format", "md"]):
        result = runner.invoke(app, [*args, "export", "--chat", "Team", *options])
        assert result.exit_code == 0, result.output
        assert result.stdout.startswith("# Team\n")
        assert "Ahmed" in result.stdout and "Sara" in result.stdout
        assert "2024-01-15T09:12:00" in result.stdout
        assert result.stdout.index("First message") < result.stdout.index("أتفقنا [details]")
        assert "unrelated chat" not in result.stdout


def test_cli_export_errors_do_not_mix_with_exported_data(tmp_path):
    args = ["--db", str(tmp_path / "p.db"), "export"]
    for options, message in (
        (["--chat", "Missing", "--format", "json"], "No messages"),
        (["--chat", "Missing", "--format", "xml"], "Invalid value"),
        (["--chat", ""], "Chat name must not be empty"),
        ([], "Missing option"),
    ):
        result = runner.invoke(app, [*args, *options])
        assert result.exit_code != 0
        assert result.stdout == ""
        assert message in result.stderr


def test_cli_export_rejects_a_name_shared_by_two_platforms(tmp_path):
    whatsapp = tmp_path / "whatsapp.txt"
    whatsapp.write_text("15/01/2024, 09:12 - Ahmed: WhatsApp only\n", encoding="utf-8")
    telegram = tmp_path / "telegram.json"
    telegram.write_text(
        json.dumps({
            "messages": [{"from": "Sara", "date": "2024-01-15T09:15:00", "text": "Telegram only"}]
        }),
        encoding="utf-8",
    )
    args = ["--db", str(tmp_path / "p.db")]
    for path in (whatsapp, telegram):
        result = runner.invoke(app, [*args, "import", str(path), "--chat", "Team"])
        assert result.exit_code == 0, result.output

    result = runner.invoke(app, [*args, "export", "--chat", "Team", "--format", "json"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "more than one platform" in result.stderr

    tg = runner.invoke(
        app,
        [*args, "export", "--chat", "Team", "--platform", "telegram", "--format", "json"],
    )
    assert tg.exit_code == 0, tg.output
    data = json.loads(tg.stdout)
    assert [m["text"] for m in data["messages"]] == ["Telegram only"]
    assert all(m["platform"] == "telegram" for m in data["messages"])

    bad = runner.invoke(
        app,
        [*args, "export", "--chat", "Team", "--platform", "sms", "--format", "json"],
    )
    assert bad.exit_code == 1
    assert bad.stdout == ""
    assert "Unknown platform" in bad.stderr

    missing = runner.invoke(
        app,
        [*args, "export", "--chat", "Team", "--platform", "whatsapp", "--format", "md"],
    )
    assert missing.exit_code == 0, missing.output
    assert "WhatsApp only" in missing.stdout
    assert "Telegram only" not in missing.stdout


def test_cli_export_markdown_escapes_markup_in_headings(tmp_path):
    chat = tmp_path / "chat.txt"
    chat.write_text(
        "15/01/2024, 09:12 - *Sara*: ## not a heading\n"
        "<b>raw</b>\n"
        "15/01/2024, 09:13 - Ahmed: plain text\n",
        encoding="utf-8",
    )
    args = ["--db", str(tmp_path / "p.db")]
    name = "*Team* <b>"
    result = runner.invoke(app, [*args, "import", str(chat), "--chat", name])
    assert result.exit_code == 0, result.output

    result = runner.invoke(app, [*args, "export", "--chat", f"  {name}  "])
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("# &#42;Team&#42; &#60;b&#62;\n")
    assert "## 2024-01-15T09:12:00 — &#42;Sara&#42;" in result.stdout
    assert "    ## not a heading" in result.stdout
    assert "    <b>raw</b>" in result.stdout
    assert "*Team*" not in result.stdout


def test_export_output_option_writes_file_and_skips_on_error(tmp_path):
    chat = tmp_path / "chat.txt"
    chat.write_text(
        "15/01/2024, 09:12 - Sara: Hello team\n"
        "15/01/2024, 09:13 - Ahmed: Hi Sara\n",
        encoding="utf-8",
    )
    args = ["--db", str(tmp_path / "p.db")]
    imported = runner.invoke(app, [*args, "import", str(chat), "--chat", "Team"])
    assert imported.exit_code == 0, imported.output

    md_out = tmp_path / "team.md"
    result = runner.invoke(
        app, [*args, "export", "--chat", "Team", "--format", "md", "--output", str(md_out)]
    )
    assert result.exit_code == 0, result.output
    assert md_out.is_file()
    assert "# Team" in md_out.read_text(encoding="utf-8")
    assert "# Team" not in result.stdout

    json_out = tmp_path / "team.json"
    result = runner.invoke(
        app, [*args, "export", "--chat", "Team", "--format", "json", "-o", str(json_out)]
    )
    assert result.exit_code == 0, result.output
    assert json_out.is_file()
    assert '"chat": "Team"' in json_out.read_text(encoding="utf-8")

    missing_out = tmp_path / "should_not_exist.json"
    bad = runner.invoke(app, [*args, "export", "--chat", "NoSuchChat", "--output", str(missing_out)])
    assert bad.exit_code == 1
    assert not missing_out.exists()

    unwritable = tmp_path / "missing_dir" / "team.md"
    failed_write = runner.invoke(app, [*args, "export", "--chat", "Team", "-o", str(unwritable)])
    assert failed_write.exit_code == 1
    assert "Could not write to" in failed_write.stderr


def test_cli_search_date_range_and_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMYAT_EMBED_BACKEND", "hash")
    chat = tmp_path / "chat.txt"
    chat.write_text(
        "01/05/2024, 09:00 - Ahmed: travel early\n"
        "10/05/2024, 15:30 - Sara: travel middle\n"
        "20/05/2024, 18:00 - Omar: travel late\n",
        encoding="utf-8",
    )
    db = tmp_path / "p.db"
    assert runner.invoke(app, ["--db", str(db), "import", str(chat)]).exit_code == 0
    assert runner.invoke(app, ["--db", str(db), "embed"]).exit_code == 0

    res = runner.invoke(
        app,
        [
            "--db", str(db), "search", "travel",
            "--since", "2024-05-01", "--until", "2024-05-10", "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    texts = {row["text"] for row in json.loads(res.output)["results"]}
    assert texts == {"travel early", "travel middle"}

    bad_date = runner.invoke(app, ["--db", str(db), "search", "travel", "--since", "2024-99-99"])
    assert bad_date.exit_code == 1
    assert "Invalid --since" in bad_date.output

    bad_range = runner.invoke(
        app,
        ["--db", str(db), "search", "travel", "--since", "2024-05-20", "--until", "2024-05-01"],
    )
    assert bad_range.exit_code == 1
    assert "must not be after" in bad_range.output

