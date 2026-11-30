from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.config import SearchConfig
from src.llm.api import LlmApi
from src.search.api import GtnhRagApi


def build_source_filter(source: str | None) -> Filter | None:
    """Build a Qdrant metadata filter for 'wiki' or 'quest' (None for 'all')."""
    if not source or source == "all":
        return None
    return Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])


@dataclass(frozen=True)
class StrategyRequest:
    """Uniform input for every search/generation strategy."""

    query: str
    search_config: SearchConfig
    limit: int | None = None
    source: str = "all"


@dataclass(frozen=True)
class StrategyResult:
    """Uniform output returned by every search/generation strategy."""

    mode: str
    query: str
    source: str
    hits: tuple[Any, ...] = ()
    answer: str | None = None
    show_previews: bool = True


@runtime_checkable
class SearchStrategyProtocol(Protocol):
    """Single protocol implemented by all CLI search/generation strategies."""

    name: str

    def execute(self, request: StrategyRequest) -> StrategyResult: ...


class DenseSearchStrategy:
    """Dense embedding search strategy."""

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
    """Sparse BM25 search strategy."""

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
    """Hybrid Dense + BM25 (RRF) search strategy."""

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
    """RAG strategy: hybrid retrieval + local LLM answer generation with citations."""

    name: str = "rag"

    def __init__(
        self,
        api: GtnhRagApi,
        llm_api: LlmApi,
        *,
        retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid",
    ) -> None:
        self.api = api
        self.llm_api = llm_api
        self.retrieval_mode = retrieval_mode

    def execute(self, request: StrategyRequest) -> StrategyResult:
        top_k = min(request.limit or self.llm_api.max_chunks, self.llm_api.max_chunks)
        hits = self.api.search(
            request.query,
            mode=self.retrieval_mode,
            search_config=request.search_config,
            limit=top_k,
            query_filter=build_source_filter(request.source),
        )
        answer = self.llm_api.run(request.query, hits)
        return StrategyResult(
            mode=f"{self.name} ({self.retrieval_mode})",
            query=request.query,
            source=request.source,
            hits=tuple(hits),
            answer=answer,
            show_previews=True,
        )
