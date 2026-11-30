import argparse
from typing import Any, Literal

from qdrant_client.models import FieldCondition, Filter, MatchValue
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from src.config import SearchConfig, load_config
from src.index.sentece_indexig import load_model
from src.search.api import GtnhRagApi
from src.search.vector.api import VectorDBProtocol
from src.search.vector.qdrant import QdrantClient

console = Console()


def _build_filter(source: str | None) -> Filter | None:
    if not source or source == "all":
        return None
    return Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])


def _render_results(hits: list[Any], query: str, source: str, mode: str) -> None:
    if not hits:
        console.print("[yellow]No results found.[/yellow]")
        return

    summary = Table(title=f"Search: {query!r} (source={source}, mode={mode})", show_lines=False)
    summary.add_column("#", style="cyan", width=3)
    summary.add_column("Score", style="green", width=7)
    summary.add_column("Source", style="magenta", width=7)
    summary.add_column("Title", style="bold white")
    summary.add_column("Location / Meta", style="dim")

    for idx, hit in enumerate(hits, start=1):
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

    for idx, hit in enumerate(hits, start=1):
        payload = hit.payload or {}
        text = str(payload.get("text", "")).strip()
        preview = text if len(text) <= 600 else text[:600].rstrip() + "..."
        title = f"[{idx}] {payload.get('title', '-')} ({hit.score:.4f})"
        console.print(Panel(preview, title=title, border_style="blue"))


def run_search(
    api: GtnhRagApi,
    query: str,
    *,
    search_config: SearchConfig,
    limit: int | None = None,
    source: str = "all",
    mode: Literal["dense", "sparse", "hybrid"] = "dense",
) -> None:
    hits = api.search(
        query,
        mode=mode,
        search_config=search_config,
        limit=limit,
        query_filter=_build_filter(source),
    )
    _render_results(hits, query, source, mode)


def interactive_tui(
    api: GtnhRagApi,
    search_config: SearchConfig,
    limit: int | None = None,
    mode: Literal["dense", "sparse", "hybrid"] = "dense",
) -> None:
    limit = limit if limit is not None else search_config.top_k
    source = "all"
    collection_name = getattr(api.vector_store, "collection_name", "Qdrant")
    console.print(
        Panel(
            "Commands: [bold]/mode dense|sparse|hybrid[/bold], "
            "[bold]/source all|wiki|quest[/bold], "
            "[bold]/top N[/bold], [bold]/help[/bold], [bold]/exit[/bold]",
            title=f"GTNH RAG Search ({collection_name})",
            border_style="green",
        )
    )

    while True:
        try:
            raw = Prompt.ask(f"[bold cyan]search[/bold cyan] [{mode}, {source}, top={limit}]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Bye.[/dim]")
            break

        text = raw.strip()
        if not text:
            continue
        if text in ("/exit", "/quit", "exit", "quit"):
            break
        if text == "/help":
            console.print(
                "  /mode dense|sparse|hybrid - switch between dense, sparse (BM25), or hybrid (RRF) search\n"
                "  /source all|wiki|quest    - filter results by source\n"
                "  /top N                    - set number of results\n"
                "  /exit                     - exit search"
            )
            continue
        if text.startswith("/mode"):
            parts = text.split(maxsplit=1)
            if len(parts) == 2 and parts[1] in ("dense", "sparse", "hybrid"):
                mode = parts[1]  # type: ignore[assignment]
                console.print(f"[green]Search mode set to: {mode}[/green]")
            else:
                console.print("[red]Usage: /mode dense|sparse|hybrid[/red]")
            continue
        if text.startswith("/source"):
            parts = text.split(maxsplit=1)
            if len(parts) == 2 and parts[1] in ("all", "wiki", "quest"):
                source = parts[1]
                console.print(f"[green]Source filter set to: {source}[/green]")
            else:
                console.print("[red]Usage: /source all|wiki|quest[/red]")
            continue
        if text.startswith("/top"):
            parts = text.split(maxsplit=1)
            if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) > 0:
                limit = int(parts[1])
                console.print(f"[green]Top-K set to: {limit}[/green]")
            else:
                console.print("[red]Usage: /top N (N > 0)[/red]")
            continue

        run_search(
            api,
            text,
            search_config=search_config,
            limit=limit,
            source=source,
            mode=mode,
        )


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Interactive TUI search over Qdrant.")
    parser.add_argument("query", nargs="*", help="Optional one-shot search query.")
    parser.add_argument("--top", type=int, default=cfg.search.top_k, help="Number of results.")
    parser.add_argument(
        "--source",
        choices=("all", "wiki", "quest"),
        default="all",
        help="Filter by source.",
    )
    parser.add_argument(
        "--mode",
        choices=("dense", "sparse", "hybrid"),
        default="dense",
        help="Search mode: dense (embeddings), sparse (BM25), or hybrid (RRF).",
    )
    args = parser.parse_args()

    with console.status("[bold green]Loading embedding model and Qdrant...[/bold green]"):
        model = load_model(cfg.index.model_name, device=cfg.index.device)
        vector_store: VectorDBProtocol = QdrantClient(cfg.qdrant)
        api = GtnhRagApi(
            vector_store=vector_store,
            persistent_db=None,
            embedding_model=model,
            default_search_config=cfg.search,
            normalize_embeddings=cfg.index.normalize_embeddings,
        )

    if args.query:
        run_search(
            api,
            " ".join(args.query),
            search_config=cfg.search,
            limit=args.top,
            source=args.source,
            mode=args.mode,
        )
    else:
        interactive_tui(api, cfg.search, limit=args.top, mode=args.mode)


if __name__ == "__main__":
    main()
