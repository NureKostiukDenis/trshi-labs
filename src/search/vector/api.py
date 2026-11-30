from typing import Any, Protocol, runtime_checkable

from qdrant_client.models import Filter

from src.config import SearchConfig


@runtime_checkable
class VectorDBProtocol(Protocol):
    """Protocol for vector search backends (e.g. QdrantClient)."""

    def search(
        self,
        vector: list[float],
        *,
        search_config: SearchConfig | None = None,
        limit: int | None = None,
        query_filter: Filter | None = None,
    ) -> list[Any]: ...
