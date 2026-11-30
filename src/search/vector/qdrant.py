from typing import Any

from qdrant_client import QdrantClient as RawQdrantClient
from qdrant_client.models import Filter, SearchParams, SparseVector

from src.config import QdrantConfig, SearchConfig, get_qdrant_client
from src.index.vectorization import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME


class QdrantClient:
    """Qdrant wrapper implementing VectorDBProtocol for vector search."""

    def __init__(
        self,
        qdrant_config: QdrantConfig,
        client: RawQdrantClient | None = None,
    ) -> None:
        self.config = qdrant_config
        self.client = client or get_qdrant_client(qdrant_config)
        self.collection_name = qdrant_config.collection_name

    def search(
        self,
        vector: list[float],
        *,
        using: str | None = DENSE_VECTOR_NAME,
        search_config: SearchConfig | None = None,
        limit: int | None = None,
        query_filter: Filter | None = None,
    ) -> list[Any]:
        """Query Qdrant using configured HNSW search params and score threshold."""
        sc = search_config or SearchConfig()
        return self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            using=using,
            query_filter=query_filter,
            limit=limit if limit is not None else sc.top_k,
            score_threshold=sc.score_threshold,
            search_params=SearchParams(hnsw_ef=sc.hnsw_ef, exact=sc.exact),
        ).points

    def sparse_search(
        self,
        sparse_vector: SparseVector,
        *,
        using: str = SPARSE_VECTOR_NAME,
        search_config: SearchConfig | None = None,
        limit: int | None = None,
        query_filter: Filter | None = None,
    ) -> list[Any]:
        """Query Qdrant using a BM25 sparse vector against the named sparse index."""
        sc = search_config or SearchConfig()
        return self.client.query_points(
            collection_name=self.collection_name,
            query=sparse_vector,
            using=using,
            query_filter=query_filter,
            limit=limit if limit is not None else sc.top_k,
        ).points
