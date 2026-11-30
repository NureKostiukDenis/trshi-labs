from typing import Any, Literal

from qdrant_client.models import Filter, SparseVector
from sentence_transformers import SentenceTransformer

from src.config import SearchConfig
from src.index.encoder.bm25enc import BM25Encoder
from src.index.sentece_indexig import encode_query
from src.search.concatenate_result import RRF, ConcatenateResultsProtocol
from src.search.persistentdb.api import PersistentDBProtocol
from src.search.vector.api import VectorDBProtocol


class GtnhRagApi:
    """High-level facade for interacting with the GTNH RAG system."""

    def __init__(
        self,
        vector_store: VectorDBProtocol,
        persistent_db: PersistentDBProtocol | None,
        embedding_model: SentenceTransformer,
        *,
        bm25_encoder: BM25Encoder | None = None,
        result_combiner: ConcatenateResultsProtocol | None = None,
        default_search_config: SearchConfig | None = None,
        normalize_embeddings: bool = True,
    ) -> None:
        self.vector_store = vector_store
        self.persistent_db = persistent_db
        self.embedding_model = embedding_model
        self.bm25_encoder = bm25_encoder or BM25Encoder()
        self.result_combiner: ConcatenateResultsProtocol = result_combiner or RRF(k=60)
        self.default_search_config = default_search_config or SearchConfig()
        self.normalize_embeddings = normalize_embeddings

    def __dense_search(
        self,
        query_vector: list[float],
        *,
        search_config: SearchConfig | None = None,
        query_filter: Filter | None = None,
        limit: int | None = None,
    ) -> list[Any]:
        return self.vector_store.search(
            query_vector,
            search_config=search_config,
            limit=limit,
            query_filter=query_filter,
        )

    def __sparse_search(
        self,
        query_vector: SparseVector,
        *,
        search_config: SearchConfig | None = None,
        query_filter: Filter | None = None,
        limit: int | None = None,
    ) -> list[Any]:

        return self.vector_store.sparse_search(
            query_vector,
            search_config=search_config,
            limit=limit,
            query_filter=query_filter,
        )

    def __hybrid_search(
        self,
        prompt: str,
        *,
        search_config: SearchConfig | None = None,
        query_filter: Filter | None = None,
        limit: int | None = None,
    ) -> list[Any]:
        cfg = search_config or self.default_search_config
        final_limit = limit if limit is not None else cfg.top_k
        prefetch_limit = max(final_limit * 2, 20)

        dense_vector = encode_query(
            self.embedding_model,
            prompt,
            query_instruction=cfg.query_instruction,
            normalize_embeddings=self.normalize_embeddings,
        )
        dense_hits = self.__dense_search(
            query_vector=dense_vector,
            search_config=cfg,
            query_filter=query_filter,
            limit=prefetch_limit,
        )

        sparse_vector = self.bm25_encoder.encode_query(prompt)
        sparse_hits = (
            self.__sparse_search(
                sparse_vector,
                search_config=cfg,
                query_filter=query_filter,
                limit=prefetch_limit,
            )
            if sparse_vector.indices
            else []
        )

        return self.result_combiner.concatenate(
            [dense_hits, sparse_hits],
            limit=final_limit,
        )

    def search(
        self,
        prompt: str,
        *,
        mode: Literal["dense", "sparse", "hybrid"] = "dense",
        search_config: SearchConfig | None = None,
        query_filter: Filter | None = None,
        limit: int | None = None,
    ) -> list[Any]:
        """Encode user prompt and retrieve top-K relevant chunks using dense, sparse, or hybrid search."""
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            return []

        cfg = search_config or self.default_search_config

        if mode == "hybrid":
            return self.__hybrid_search(
                cleaned_prompt,
                search_config=cfg,
                query_filter=query_filter,
                limit=limit,
            )

        if mode == "sparse":
            sparse_vector = self.bm25_encoder.encode_query(cleaned_prompt)
            if not sparse_vector.indices:
                return []

            return self.__sparse_search(
                sparse_vector,
                search_config=cfg,
                query_filter=query_filter,
                limit=limit,
            )

        if mode == "dense":
            query_vector = encode_query(
                self.embedding_model,
                cleaned_prompt,
                query_instruction=cfg.query_instruction,
                normalize_embeddings=self.normalize_embeddings,
            )
            return self.__dense_search(
                query_vector=query_vector,
                search_config=cfg,
                query_filter=query_filter,
                limit=limit,
            )

        raise ValueError(f"Unsupported search mode: {mode}")
