from typing import Any

from qdrant_client.models import Filter
from sentence_transformers import SentenceTransformer

from src.config import SearchConfig
from src.index.sentece_indexig import encode_query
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
        default_search_config: SearchConfig | None = None,
        normalize_embeddings: bool = True,
    ) -> None:
        self.vector_store = vector_store
        self.persistent_db = persistent_db
        self.embedding_model = embedding_model
        self.default_search_config = default_search_config or SearchConfig()
        self.normalize_embeddings = normalize_embeddings

    def search(
        self,
        prompt: str,
        *,
        search_config: SearchConfig | None = None,
        query_filter: Filter | None = None,
        limit: int | None = None,
    ) -> list[Any]:
        """Encode user prompt and retrieve top-K relevant chunks from the vector store."""
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            return []

        cfg = search_config or self.default_search_config
        query_vector = encode_query(
            self.embedding_model,
            cleaned_prompt,
            query_instruction=cfg.query_instruction,
            normalize_embeddings=self.normalize_embeddings,
        )
        return self.vector_store.search(
            query_vector,
            search_config=cfg,
            limit=limit,
            query_filter=query_filter,
        )
