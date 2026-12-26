"""Command-line interface for Память."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import sys
from contextlib import ExitStack
from datetime import date
from enum import StrEnum
from importlib import resources
from pathlib import Path
from string import punctuation
from typing import Annotated, NoReturn, Optional

import httpx
import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.table import Table

from . import __version__
from .config import Settings
from .importers import PLATFORMS
from .index.embedder import fastembed_available, make_embedder, resolved_backend
from .index.indexer import embed_pending, index_file
from .search.service import MODES, run_search
from .storage import connect, has_vec, iter_messages, list_chats, stats
from .summarize import ollama_client

app = typer.Typer(
    add_completion=False,
    help=(
        "Память — search your WhatsApp, Telegram, Discord, and Signal chats locally, "
        "without uploading your data."
    ),
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"pamyat {__version__}")
        raise typer.Exit()


def _fail(message: str) -> NoReturn:
    console.print(f"[bold red]Error:[/bold red] {escape(message)}")
    raise typer.Exit(code=1)


def _emit_json(data: object) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2, default=str))


@app.callback()
def main(
    ctx: typer.Context,
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
    db: Optional[Path] = typer.Option(
        None,
        "--db",
        help="Path to the SQLite database (default: ~/.pamyat/pamyat.db).",
    ),
) -> None:
    ctx.ensure_object(dict)
    ctx.obj["db"] = db
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


def _settings(ctx: typer.Context) -> Settings:
    db = ctx.obj.get("db") if ctx.obj else None
    try:
        return Settings.from_env(db)
    except ValueError as exc:
        _fail(str(exc))


def _config_line(label: str, value: str) -> None:
    console.print(f"  [bold]{escape(label)}[/bold]: {escape(value)}")


@app.command("import")
def import_cmd(
    ctx: typer.Context,
    paths: list[Path] = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="Exported chat files (.txt for WhatsApp or Signal, .json for Telegram or Discord).",
    ),
    platform: str = typer.Option(
        "auto",
        "--platform",
        "-p",
        help="auto, whatsapp, telegram, discord, or signal.",
    ),
    chat: Optional[str] = typer.Option(
        None, "--chat", help="Custom chat name instead of the file name."
    ),
) -> None:
    """Import exported chats into the local database."""
    settings = _settings(ctx)
    platform = platform.lower()
    if platform not in ("auto", *PLATFORMS):
        _fail(f"Unknown platform: {platform}. Choices: auto, {', '.join(PLATFORMS)}")

    conn = connect(settings.db_path)
    try:
        total_imported = 0
        total_duplicates = 0
        for path in paths:
            try:
                summary = index_file(conn, path, platform=platform, chat_id=chat)
            except (ValueError, OSError) as exc:
                _fail(f"Could not read {path.name}: {exc}")
            total_imported += summary.imported
            total_duplicates += summary.duplicates
            console.print(
                f"[green]{escape(path.name)}[/green]: {summary.imported} new, "
                f"{summary.duplicates} duplicate"
            )
        console.print(
            f"Total: {total_imported} new messages, {total_duplicates} duplicates. "
            f"Database: {escape(str(settings.db_path))}"
        )
        if total_imported:
            console.print("Next: run [bold]pamyat embed[/bold] to build the semantic index.")
    finally:
        conn.close()


@app.command("embed")
def embed_cmd(
    ctx: typer.Context,
    reset: bool = typer.Option(
        False, "--reset", help="Delete all embeddings and rebuild them."
    ),
) -> None:
    """Build vector embeddings for imported messages."""
    settings = _settings(ctx)
    conn = connect(settings.db_path)
    try:
        try:
            embedder = make_embedder(settings)
        except Exception as exc:
            _fail(f"Could not load the embedding model: {exc}")
        try:
            count = embed_pending(conn, embedder, reset=reset)
        except RuntimeError as exc:
            _fail(str(exc))
        model_name = getattr(embedder, "model_name", embedder.name)
        console.print(
            f"Embedded {count} messages using {embedder.name} ({model_name})."
        )
        if embedder.name == "hash":
            console.print(
                "[yellow]Note:[/yellow] "
                + escape(
                    "You are using the fallback index (words only). "
                    "For real semantic search install: pip install 'pamyat[semantic]'"
                )
            )
    finally:
        conn.close()


@app.command("search")
def search_cmd(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="Your question or search words."),
    limit: int = typer.Option(10, "--limit", "-k", min=1, max=100, help="Number of results."),
    mode: str = typer.Option(
        "hybrid", "--mode", help="hybrid (default), fts, or semantic."
    ),
    chat: Optional[str] = typer.Option(None, "--chat", help="Search inside one chat."),
    since: Optional[str] = typer.Option(
        None, "--since", help="Only messages on or after YYYY-MM-DD."
    ),
    until: Optional[str] = typer.Option(
        None, "--until", help="Only messages on or before YYYY-MM-DD."
    ),
    json_output: bool = typer.Option(False, "--json", help="Print results as JSON."),
) -> None:
    """Search messages with keywords, vectors, or both."""
    settings = _settings(ctx)
    mode = mode.lower()
    if mode not in MODES:
        _fail(f"Unknown search mode: {mode}. Choices: {', '.join(MODES)}")
    if since is not None:
        try:
            since = date.fromisoformat(since).isoformat()
        except ValueError:
            _fail(f"Invalid --since date: {since!r}. Expected YYYY-MM-DD.")
    if until is not None:
        try:
            until = date.fromisoformat(until).isoformat()
        except ValueError:
            _fail(f"Invalid --until date: {until!r}. Expected YYYY-MM-DD.")
    if since and until and since > until:
        _fail(f"--since ({since}) must not be after --until ({until}).")

    conn = connect(settings.db_path)
    try:
        embedder = None
        if mode in ("hybrid", "semantic"):
            try:
                embedder = make_embedder(settings)
            except Exception as exc:
                _fail(f"Could not load the embedding model: {exc}")
        try:
            results = run_search(
                conn,
                query,
                k=limit,
                mode=mode,
                chat_id=chat,
                since=since,
                until=until,
                embedder=embedder,
            )
        except ValueError as exc:
            _fail(str(exc))

        if json_output:
            _emit_json(
                {
                    "query": query,
                    "mode": mode,
                    "warning": results.warning,
                    "results": [
                        {
                            "id": hit.message["id"],
                            "rank": hit.rank,
                            "score": round(hit.score, 6),
                            "platform": hit.message["platform"],
                            "chat_id": hit.message["chat_id"],
                            "sender": hit.message["sender"],
                            "timestamp": hit.message["timestamp"],
                            "text": hit.message["text"],
                        }
                        for hit in results.hits
                    ],
                }
            )
            return

        if results.warning:
            console.print(f"[yellow]Note:[/yellow] {escape(results.warning)}")
        if not results.hits:
            console.print("No results.")
            return
        for hit in results.hits:
            message = hit.message
            console.print(
                f"[bold cyan]{hit.rank}.[/bold cyan] "
                f"[bold]{escape(str(message['sender']))}[/bold] — "
                f"[dim]{escape(str(message['timestamp']))} · "
                f"{escape(str(message['platform']))} / "
                f"{escape(str(message['chat_id']))} · score {hit.score:.4f}[/dim]"
            )
            console.print(f"   {escape(str(message['text']))}\n")
    finally:
        conn.close()


class ExportFormat(StrEnum):
    MARKDOWN = "md"
    JSON = "json"


def _markdown_heading(text: str) -> str:
    # Keep chat and sender names from introducing Markdown or HTML markup.
    line = " ".join(text.splitlines())
    return "".join(f"&#{ord(char)};" if char in punctuation else char for char in line)


def _write_export(output: Path, content: str, count: int) -> None:
    try:
        output.write_text(content, encoding="utf-8")
    except OSError as exc:
        typer.echo(f"Error: Could not write to {output}: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Exported {count} messages to {output}")


@app.command("export")
def export_cmd(
    ctx: typer.Context,
    chat: Annotated[str, typer.Option("--chat", help="Name of the chat to export.")],
    output_format: Annotated[
        ExportFormat, typer.Option("--format", help="Export format: md or json.")
    ] = ExportFormat.MARKDOWN,
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Write export to this file instead of stdout."),
    ] = None,
    platform: Annotated[
        Optional[str],
        typer.Option(
            "--platform", help="Platform to export: whatsapp, telegram, discord, or signal."
        ),
    ] = None,
) -> None:
    """Export a local chat to stdout (or a file with --output) in chronological order."""
    chat = chat.strip()
    if not chat:
        typer.echo("Error: Chat name must not be empty.", err=True)
        raise typer.Exit(code=1)

    chosen_platform: Optional[str] = None
    if platform is not None:
        chosen_platform = platform.strip().lower()
        if chosen_platform not in PLATFORMS:
            choices = ", ".join(PLATFORMS)
            typer.echo(f"Error: Unknown platform '{platform}'. Choices: {choices}.", err=True)
            raise typer.Exit(code=1)

    settings = _settings(ctx)
    conn = connect(settings.db_path)
    try:
        rows = iter_messages(conn, chat_id=chat)
    finally:
        conn.close()
    if chosen_platform is not None:
        rows = [row for row in rows if row["platform"] == chosen_platform]
    if not rows:
        typer.echo("Error: No messages found for that chat. Run pamyat chats for names.", err=True)
        raise typer.Exit(code=1)

    if len({row["platform"] for row in rows}) > 1:
        typer.echo("Error: That chat name exists on more than one platform.", err=True)
        raise typer.Exit(code=1)

    if output_format == ExportFormat.JSON:
        fields = ("platform", "chat_id", "sender", "timestamp", "text")
        payload = {"chat": chat, "messages": [{key: row[key] for key in fields} for row in rows]}
        if output is not None:
            rendered_json = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
            _write_export(output, rendered_json, len(rows))
            return
        _emit_json(payload)
        return

    lines = [f"# {_markdown_heading(chat)}"]
    for row in rows:
        sender = _markdown_heading(row["sender"])
        lines.append(f"\n## {row['timestamp']} — {sender}\n")
        # Indented code preserves the transcript without interpreting its markup.
        for line in row["text"].split("\n"):
            lines.append(f"    {line}")
    rendered = "\n".join(lines) + "\n"
    if output is not None:
        _write_export(output, rendered, len(rows))
        return
    typer.echo(rendered, nl=False)


@app.command("summarize")
def summarize_cmd(
    ctx: typer.Context,
    chat: Optional[str] = typer.Option(None, "--chat", help="Chat to summarize."),
    last: Optional[int] = typer.Option(
        None, "--last", min=1, help="Summarize only the last N messages."
    ),
    model: Optional[str] = typer.Option(None, "--model", help="Ollama model."),
    json_output: bool = typer.Option(False, "--json", help="Print the summary as JSON."),
) -> None:
    """Summarize a chat in Arabic with a local Ollama model."""
    settings = _settings(ctx)
    conn = connect(settings.db_path)
    try:
        rows = iter_messages(conn, chat_id=chat)
        if not rows:
            _fail("No messages. Import a chat first with pamyat import.")
        if last:
            rows = rows[-last:]
        lines = ollama_client.format_messages(rows)
        chosen_model = model or settings.ollama_model
        try:
            summary = ollama_client.summarize(
                lines, model=chosen_model, url=settings.ollama_url
            )
        except (RuntimeError, ValueError) as exc:
            _fail(str(exc))

        if json_output:
            _emit_json(
                {"chat": chat or "*", "model": chosen_model, "summary": summary}
            )
            return
        console.print(
            f"[bold]Chat summary[/bold] [dim]({escape(chosen_model)})[/dim]\n"
        )
        console.print(Markdown(summary))
    finally:
        conn.close()


@app.command("tasks")
def tasks_cmd(
    ctx: typer.Context,
    chat: Optional[str] = typer.Option(None, "--chat", help="Chat to analyze."),
    last: Optional[int] = typer.Option(
        None, "--last", min=1, help="Analyze only the last N messages."
    ),
    model: Optional[str] = typer.Option(None, "--model", help="Ollama model."),
) -> None:
    """Extract commitments and promises as JSON using a local Ollama model."""
    settings = _settings(ctx)
    conn = connect(settings.db_path)
    try:
        rows = iter_messages(conn, chat_id=chat)
        if not rows:
            _fail("No messages. Import a chat first with pamyat import.")
        if last:
            rows = rows[-last:]
        lines = ollama_client.format_messages(rows)
        try:
            tasks = ollama_client.extract_tasks(
                lines, model=model or settings.ollama_model, url=settings.ollama_url
            )
        except (RuntimeError, ValueError) as exc:
            _fail(str(exc))
        typer.echo(json.dumps(tasks, ensure_ascii=False, indent=2))
    finally:
        conn.close()


@app.command("chats")
def chats_cmd(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Print results as JSON."),
) -> None:
    """List imported chats and message counts."""
    settings = _settings(ctx)
    conn = connect(settings.db_path)
    try:
        rows = list_chats(conn)
    finally:
        conn.close()

    if json_output:
        _emit_json([dict(row) for row in rows])
        return
    if not rows:
        console.print("No chats yet. Run pamyat import first.")
        return
    table = Table(title="Chats")
    table.add_column("Platform")
    table.add_column("Chat")
    table.add_column("Messages", justify="right")
    table.add_column("First message")
    table.add_column("Last message")
    for row in rows:
        table.add_row(
            escape(str(row["platform"])),
            escape(str(row["chat_id"])),
            str(row["messages"]),
            escape(str(row["first_at"])),
            escape(str(row["last_at"])),
        )
    console.print(table)


@app.command("stats")
def stats_cmd(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Print statistics as JSON."),
) -> None:
    """Show database statistics."""
    settings = _settings(ctx)
    conn = connect(settings.db_path)
    try:
        data = stats(conn)
        data["db"] = str(settings.db_path)
        data["sqlite_vec"] = has_vec(conn)
    finally:
        conn.close()

    if json_output:
        _emit_json(data)
        return
    _config_line("Database", str(settings.db_path))
    _config_line("Messages", str(data["messages"]))
    _config_line("Chats", str(data["chats"]))
    _config_line("Embedded", str(data["embedded"]))
    _config_line(
        "sqlite-vec", "enabled" if data["sqlite_vec"] else "not enabled (fallback is used)"
    )


@app.command("doctor")
def doctor_cmd(ctx: typer.Context) -> None:
    """Check the local setup and report missing optional parts."""
    settings = _settings(ctx)
    py_ok = sys.version_info >= (3, 11)
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    memory = sqlite3.connect(":memory:")
    try:
        memory.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        fts_ok = True
    except sqlite3.OperationalError:
        fts_ok = False
    finally:
        memory.close()

    conn = connect(settings.db_path)
    try:
        vec_ok = has_vec(conn)
        vec_version = (
            conn.execute("SELECT vec_version()").fetchone()[0] if vec_ok else "-"
        )
        data = stats(conn)
    finally:
        conn.close()

    ollama_ok = False
    ollama_detail = "not running"
    try:
        response = httpx.get(f"{settings.ollama_url}/api/tags", timeout=2.0)
        response.raise_for_status()
        models = response.json().get("models", [])
        names = [str(model.get("name", "")) for model in models]
        ollama_ok = True
        ollama_detail = f"{len(names)} models available"
        if settings.ollama_model not in names:
            ollama_detail += f" (model {settings.ollama_model} is not pulled)"
    except Exception:
        pass

    backend = resolved_backend(settings)
    embed_detail = (
        "hash (built-in fallback, words only)"
        if backend == "hash"
        else f"{backend} / {settings.embed_model}"
    )
    console.print("[bold]Память doctor[/bold]\n")
    checks = [
        (py_ok, "Python", py_version),
        (fts_ok, "SQLite FTS5", f"SQLite {sqlite3.sqlite_version}"),
        (
            vec_ok,
            "sqlite-vec",
            vec_version if vec_ok else "not installed, cosine scan is used",
        ),
        (
            fastembed_available(),
            "fastembed",
            "installed" if fastembed_available() else "not installed (pip install 'pamyat[semantic]')",
        ),
        (True, "Embedding engine", embed_detail),
        (ollama_ok, "Ollama", f"{settings.ollama_url} — {ollama_detail}"),
        (
            True,
            "Database",
            f"{settings.db_path} — {data['messages']} messages, {data['embedded']} embedded",
        ),
        (True, "Privacy", "no connection outside localhost is allowed"),
    ]
    for ok, name, detail in checks:
        status = "[green]OK[/green]" if ok else "[yellow]MISSING[/yellow]"
        console.print(f"{status}  [bold]{escape(name)}[/bold]: {escape(detail)}")


@app.command("demo")
def demo_cmd(ctx: typer.Context) -> None:
    """Try Память in 30 seconds with bundled sample chats."""
    settings = _settings(ctx)
    demo_db = Path((ctx.obj.get("db") if ctx.obj else None) or "pamyat-demo.db")
    demo_settings = dataclasses.replace(
        Settings.from_env(demo_db), embed_backend="hash"
    )

    conn = connect(demo_settings.db_path)
    try:
        with ExitStack() as stack:
            whatsapp_path = stack.enter_context(
                resources.as_file(
                    resources.files("pamyat").joinpath("data", "sample_whatsapp.txt")
                )
            )
            telegram_path = stack.enter_context(
                resources.as_file(
                    resources.files("pamyat").joinpath("data", "sample_telegram.json")
                )
            )
            wa_summary = index_file(
                conn, whatsapp_path, platform="whatsapp", chat_id="رحلة العمل"
            )
            tg_summary = index_file(conn, telegram_path, platform="telegram")
        embedder = make_embedder(demo_settings)
        embedded = embed_pending(conn, embedder)

        console.print(
            f"[bold]Память demo[/bold] — {escape(str(demo_settings.db_path))}"
        )
        console.print(
            f"Imported {wa_summary.imported + tg_summary.imported} messages, "
            f"and embedded {embedded} messages for the demo search.\n"
        )
        query = "موعد السفر"
        results = run_search(conn, query, k=3, mode="hybrid", embedder=embedder)
        console.print(f"[bold]Sample question:[/bold] {query}\n")
        for hit in results.hits:
            message = hit.message
            console.print(
                f"[bold cyan]{hit.rank}.[/bold cyan] "
                f"[bold]{escape(str(message['sender']))}[/bold] — "
                f"[dim]{escape(str(message['timestamp']))} · "
                f"{escape(str(message['chat_id']))}[/dim]"
            )
            console.print(f"   {escape(str(message['text']))}\n")
        console.print("Try now:")
        console.print(
            f'  pamyat --db "{demo_db}" search "ماذا وعد أحمد؟"', markup=False
        )
        console.print(f'  pamyat --db "{demo_db}" chats', markup=False)
        console.print(f'  pamyat --db "{demo_db}" stats', markup=False)
    finally:
        conn.close()
