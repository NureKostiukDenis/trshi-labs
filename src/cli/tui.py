import signal
from collections.abc import Sequence
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.application import run_in_terminal
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.cli.history import HistoryEntry, SessionHistory
from src.cli.strategies import SearchStrategyProtocol, StrategyRequest, StrategyResult
from src.config import SearchConfig

console = Console()


def _register_extended_escape_sequences() -> None:
    """Map Shift+Enter and Ctrl+Backspace CSI sequences for modern Linux terminals."""
    ANSI_SEQUENCES["\x1b[13;2u"] = (Keys.Escape, Keys.Enter)
    ANSI_SEQUENCES["\x1b[27;2;13~"] = (Keys.Escape, Keys.Enter)
    ANSI_SEQUENCES["\x1b[127;5u"] = (Keys.Escape, Keys.Backspace)
    ANSI_SEQUENCES["\x1b[8;5u"] = (Keys.Escape, Keys.Backspace)


def _build_key_bindings() -> KeyBindings:
    """Configure caret navigation (Ctrl+Left/Right), Ctrl+Backspace, Enter submit, Shift+Enter newline."""
    kb = KeyBindings()

    @kb.add("enter")
    def _submit(event: Any) -> None:
        event.current_buffer.validate_and_handle()

    @kb.add("escape", "enter")
    @kb.add("c-j")
    def _insert_newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    @kb.add("c-left")
    def _word_left(event: Any) -> None:
        buf = event.current_buffer
        pos = buf.document.find_previous_word_beginning(count=1)
        if pos is not None:
            buf.cursor_position += pos
        else:
            buf.cursor_position = 0

    @kb.add("c-right")
    def _word_right(event: Any) -> None:
        buf = event.current_buffer
        pos = buf.document.find_next_word_ending(count=1)
        if pos is not None:
            buf.cursor_position += pos
        else:
            buf.cursor_position = len(buf.text)

    @kb.add("escape", "c-h")
    @kb.add("c-w")
    def _delete_word_backward(event: Any) -> None:
        buf = event.current_buffer
        pos = buf.document.find_previous_word_beginning(count=1)
        if pos is not None and pos < 0:
            buf.delete_before_cursor(count=-pos)
        elif buf.cursor_position > 0:
            buf.delete_before_cursor(count=buf.cursor_position)

    return kb


def _render_banner(collection_name: str, mode_names: Sequence[str]) -> None:
    modes_str = "|".join(mode_names)
    console.print(
        Panel(
            f"Commands: [bold]/mode {modes_str}[/bold], "
            "[bold]/source all|wiki|quest[/bold], "
            "[bold]/top N[/bold], [bold]/clear[/bold], [bold]/help[/bold], [bold]/exit[/bold]",
            title=f"GTNH RAG Search ({collection_name})",
            border_style="green",
        )
    )


def render_result(result: StrategyResult) -> None:
    """Render any uniform StrategyResult without knowing which concrete strategy produced it."""
    if not result.hits:
        console.print("[yellow]No results found.[/yellow]")
    else:
        summary = Table(
            title=f"Search: {result.query!r} (source={result.source}, mode={result.mode})",
            show_lines=False,
        )
        summary.add_column("#", style="cyan", width=3)
        summary.add_column("Score", style="green", width=7)
        summary.add_column("Source", style="magenta", width=7)
        summary.add_column("Title", style="bold white")
        summary.add_column("Location / Meta", style="dim")

        for idx, hit in enumerate(result.hits, start=1):
            payload = hit.payload or {}
            src = str(payload.get("source", "-"))
            title = str(payload.get("title", "-"))
            if src == "wiki":
                meta = str(payload.get("section", ""))
                if payload.get("tier"):
                    meta += f" | tier={payload['tier']}"
            else:
                meta = str(payload.get("chapter", ""))
                if payload.get("quest_id"):
                    meta += f" | id={payload['quest_id']}"
            summary.add_row(str(idx), f"{hit.score:.4f}", src, title, meta)

        console.print(summary)

        if result.show_previews:
            for idx, hit in enumerate(result.hits, start=1):
                payload = hit.payload or {}
                text = str(payload.get("text", "")).strip()
                preview = text if len(text) <= 600 else text[:600].rstrip() + "..."
                title = f"[{idx}] {payload.get('title', '-')} ({hit.score:.4f})"
                console.print(Panel(preview, title=title, border_style="blue"))

    if result.answer is not None:
        console.print(Panel(result.answer, title="LLM Answer", border_style="green"))


def _render_entry(entry: HistoryEntry) -> None:
    if entry.kind == "message":
        console.print(entry.message)
        return
    if entry.result is not None:
        render_result(entry.result)


def _redraw_tui(
    history: SessionHistory,
    collection_name: str,
    mode_names: Sequence[str],
) -> None:
    """Clear terminal and re-render entire TUI strictly from SessionHistory."""
    console.clear()
    _render_banner(collection_name, mode_names)
    for entry in history.entries():
        _render_entry(entry)


def interactive_tui(
    strategies: Sequence[SearchStrategyProtocol],
    search_config: SearchConfig,
    *,
    collection_name: str = "Qdrant",
    limit: int | None = None,
    initial_mode: str | None = None,
) -> None:
    """Run interactive TUI over injected SearchStrategyProtocol implementations (IoC)."""
    if not strategies:
        raise ValueError("At least one SearchStrategyProtocol must be provided.")

    strategy_map: dict[str, SearchStrategyProtocol] = {s.name: s for s in strategies}
    mode_names = list(strategy_map.keys())
    modes_str = "|".join(mode_names)

    active_mode = initial_mode if initial_mode in strategy_map else mode_names[0]
    limit = limit if limit is not None else search_config.top_k
    source = "all"

    _register_extended_escape_sequences()
    history = SessionHistory()
    session: PromptSession[str] = PromptSession(
        multiline=True,
        mouse_support=False,
        key_bindings=_build_key_bindings(),
    )

    def _on_resize(signum: int, frame: Any) -> None:
        if session.app.is_running:
            session.app.loop.call_soon_threadsafe(
                lambda: run_in_terminal(lambda: _redraw_tui(history, collection_name, mode_names))
            )
        else:
            _redraw_tui(history, collection_name, mode_names)

    prev_sigwinch = signal.getsignal(signal.SIGWINCH) if hasattr(signal, "SIGWINCH") else None
    if hasattr(signal, "SIGWINCH"):
        signal.signal(signal.SIGWINCH, _on_resize)

    try:
        _redraw_tui(history, collection_name, mode_names)

        while True:
            try:
                prompt_label = ANSI(f"\x1b[1;36msearch\x1b[0m [{active_mode}, {source}, top={limit}]: ")
                raw = session.prompt(prompt_label)
            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Bye.[/dim]")
                break

            text = raw.strip()
            if not text:
                continue
            if text.startswith("/"):
                cmd_text = "/" + text[1:].lstrip()
                parts = cmd_text.split()
                cmd = parts[0].lower()
                arg = parts[1] if len(parts) >= 2 else ""

                if cmd in ("/exit", "/quit"):
                    break
                if cmd == "/clear":
                    history.clear()
                    _redraw_tui(history, collection_name, mode_names)
                    continue
                if cmd == "/help":
                    history.append(
                        HistoryEntry(
                            kind="message",
                            message=(
                                f"  /mode {modes_str} - switch active strategy\n"
                                "  /source all|wiki|quest - filter results by source\n"
                                "  /top N                 - set number of results\n"
                                "  /clear                 - clear runtime history\n"
                                "  /exit                  - exit search\n"
                                "  Keys: Ctrl+Left/Right (word move), Ctrl+Backspace (word delete), "
                                "Shift+Enter (newline)"
                            ),
                        )
                    )
                    _redraw_tui(history, collection_name, mode_names)
                    continue
                if cmd == "/mode":
                    if arg in strategy_map:
                        active_mode = arg
                        msg = f"[green]Search mode set to: {active_mode}[/green]"
                    else:
                        msg = f"[red]Usage: /mode {modes_str}[/red]"
                    history.append(HistoryEntry(kind="message", message=msg))
                    _redraw_tui(history, collection_name, mode_names)
                    continue
                if cmd == "/source":
                    if arg in ("all", "wiki", "quest"):
                        source = arg
                        msg = f"[green]Source filter set to: {source}[/green]"
                    else:
                        msg = "[red]Usage: /source all|wiki|quest[/red]"
                    history.append(HistoryEntry(kind="message", message=msg))
                    _redraw_tui(history, collection_name, mode_names)
                    continue
                if cmd == "/top":
                    if arg.isdigit() and int(arg) > 0:
                        limit = int(arg)
                        msg = f"[green]Top-K set to: {limit}[/green]"
                    else:
                        msg = "[red]Usage: /top N (N > 0)[/red]"
                    history.append(HistoryEntry(kind="message", message=msg))
                    _redraw_tui(history, collection_name, mode_names)
                    continue
            if text in ("exit", "quit"):
                break

            strategy = strategy_map[active_mode]
            request = StrategyRequest(
                query=text,
                search_config=search_config,
                limit=limit,
                source=source,
            )
            with console.status(f"[bold green]Running {strategy.name}...[/bold green]"):
                result = strategy.execute(request)

            history.append(HistoryEntry(kind="result", result=result))
            _redraw_tui(history, collection_name, mode_names)
    finally:
        if hasattr(signal, "SIGWINCH") and prev_sigwinch is not None:
            signal.signal(signal.SIGWINCH, prev_sigwinch)
