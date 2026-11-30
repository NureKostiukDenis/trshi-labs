import argparse

from src.cli.strategies import (
    DenseSearchStrategy,
    HybridSearchStrategy,
    RagSearchStrategy,
    SearchStrategyProtocol,
    SparseSearchStrategy,
    StrategyRequest,
)
from src.cli.tui import console, interactive_tui, render_result
from src.config import load_config
from src.index.sentece_indexig import load_model
from src.llm.api import LlmApi
from src.search.api import GtnhRagApi
from src.search.persistentdb.api import PersistentDBProtocol
from src.search.persistentdb.postgress import PostgresDB
from src.search.vector.api import VectorDBProtocol
from src.search.vector.qdrant import QdrantClient

AVAILABLE_MODES = (
    DenseSearchStrategy.name,
    SparseSearchStrategy.name,
    HybridSearchStrategy.name,
    RagSearchStrategy.name,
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
        choices=AVAILABLE_MODES,
        default=AVAILABLE_MODES[0],
        help=f"Search strategy mode: {', '.join(AVAILABLE_MODES)}.",
    )
    args = parser.parse_args()

    with console.status("[bold green]Loading embedding model and Qdrant...[/bold green]"):
        model = load_model(cfg.index.model_name, device=cfg.index.device)
        vector_store: VectorDBProtocol = QdrantClient(cfg.qdrant)
        persistent_db: PersistentDBProtocol = PostgresDB(cfg.db)
        api = GtnhRagApi(
            vector_store=vector_store,
            persistent_db=persistent_db,
            embedding_model=model,
            llm_api=LlmApi(max_chunks=min(args.top, 5)),
            default_search_config=cfg.search,
            normalize_embeddings=cfg.index.normalize_embeddings,
        )

    strategies: list[SearchStrategyProtocol] = [
        DenseSearchStrategy(api),
        SparseSearchStrategy(api),
        HybridSearchStrategy(api),
        RagSearchStrategy(api),
    ]
    strategy_map = {s.name: s for s in strategies}

    if args.query:
        strategy = strategy_map[args.mode]
        request = StrategyRequest(
            query=" ".join(args.query),
            search_config=cfg.search,
            limit=args.top,
            source=args.source,
        )
        result = strategy.execute(request)
        render_result(result)
    else:
        interactive_tui(
            strategies,
            cfg.search,
            collection_name=getattr(api.vector_store, "collection_name", "Qdrant"),
            limit=args.top,
            initial_mode=args.mode,
        )


if __name__ == "__main__":
    main()
