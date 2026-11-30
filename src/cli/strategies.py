from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.config import SearchConfig
from src.search.api import GtnhRagApi


def build_source_filter(source: str | None) -> Filter | None:
    """Build a Qdrant metadata filter for 'wiki' or 'quest' (None for 'all')."""
    if not source or source == "all":
        return None
    return Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])


@dataclass(frozen=True)
class StrategyRequest:
    """Uniform input for every CLI search/generation strategy."""

    query: str
    search_config: SearchConfig
    limit: int | None = None
    source: str = "all"


@dataclass(frozen=True)
class StrategyResult:
    """Uniform output returned by every CLI search/generation strategy."""

    mode: str
    query: str
    source: str
    hits: tuple[Any, ...] = ()
    answer: str | None = None
    show_previews: bool = True


@runtime_checkable
class SearchStrategyProtocol(Protocol):
    """Single protocol implemented by all CLI strategies delegating to GtnhRagApi."""

    name: str

    def execute(self, request: StrategyRequest) -> StrategyResult: ...


class DenseSearchStrategy:
    """CLI strategy invoking GtnhRagApi dense search."""

    name: str = "dense"

    def __init__(self, api: GtnhRagApi) -> None:
        self.api = api

    def execute(self, request: StrategyRequest) -> StrategyResult:
        hits = self.api.search(
            request.query,
            mode="dense",
            search_config=request.search_config,
            limit=request.limit,
            query_filter=build_source_filter(request.source),
        )
        return StrategyResult(
            mode=self.name,
            query=request.query,
            source=request.source,
            hits=tuple(hits),
        )


class SparseSearchStrategy:
    """CLI strategy invoking GtnhRagApi sparse (BM25) search."""

    name: str = "sparse"

    def __init__(self, api: GtnhRagApi) -> None:
        self.api = api

    def execute(self, request: StrategyRequest) -> StrategyResult:
        hits = self.api.search(
            request.query,
            mode="sparse",
            search_config=request.search_config,
            limit=request.limit,
            query_filter=build_source_filter(request.source),
        )
        return StrategyResult(
            mode=self.name,
            query=request.query,
            source=request.source,
            hits=tuple(hits),
        )


class HybridSearchStrategy:
    """CLI strategy invoking GtnhRagApi hybrid (Dense + BM25 RRF) search."""

    name: str = "hybrid"

    def __init__(self, api: GtnhRagApi) -> None:
        self.api = api

    def execute(self, request: StrategyRequest) -> StrategyResult:
        hits = self.api.search(
            request.query,
            mode="hybrid",
            search_config=request.search_config,
            limit=request.limit,
            query_filter=build_source_filter(request.source),
        )
        return StrategyResult(
            mode=self.name,
            query=request.query,
            source=request.source,
            hits=tuple(hits),
        )


class RagSearchStrategy:
    """CLI strategy invoking GtnhRagApi full RAG pipeline (retrieval + DB + LLM)."""

    name: str = "rag"

    def __init__(
        self,
        api: GtnhRagApi,
        *,
        retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid",
        max_db_items: int = 2,
    ) -> None:
        self.api = api
        self.retrieval_mode = retrieval_mode
        self.max_db_items = max_db_items

    def execute(self, request: StrategyRequest) -> StrategyResult:
        response = self.api.rag(
            request.query,
            retrieval_mode=self.retrieval_mode,
            search_config=request.search_config,
            query_filter=build_source_filter(request.source),
            limit=request.limit,
            max_db_items=self.max_db_items,
        )
        return StrategyResult(
            mode=f"{self.name} ({self.retrieval_mode})",
            query=request.query,
            source=request.source,
            hits=response.hits,
            answer=response.answer,
            show_previews=True,
        )
