import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    Modifier,
    OptimizersConfigDiff,
    PayloadSchemaType,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from src.config import QdrantConfig, get_qdrant_client

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

DISTANCE_MAP: dict[str, Distance] = {
    "cosine": Distance.COSINE,
    "dot": Distance.DOT,
    "euclid": Distance.EUCLID,
    "manhattan": Distance.MANHATTAN,
}

DEFAULT_PAYLOAD_INDEXES: dict[str, PayloadSchemaType] = {
    "source": PayloadSchemaType.KEYWORD,
    "title": PayloadSchemaType.KEYWORD,
    "section": PayloadSchemaType.KEYWORD,
    "tier": PayloadSchemaType.KEYWORD,
    "categories": PayloadSchemaType.KEYWORD,
    "chapter": PayloadSchemaType.KEYWORD,
    "quest_id": PayloadSchemaType.KEYWORD,
    "is_main": PayloadSchemaType.BOOL,
    "required_items": PayloadSchemaType.KEYWORD,
}


class QdrantVectorizer:
    """Helper for building Qdrant PointStruct objects and managing collection indexes."""

    def __init__(
        self,
        qdrant_config: QdrantConfig,
        client: QdrantClient | None = None,
    ) -> None:
        self.config = qdrant_config
        self.client = client or get_qdrant_client(qdrant_config)
        self.collection_name = qdrant_config.collection_name

    @staticmethod
    def generate_point_id(payload: Mapping[str, Any]) -> str:
        """Generate a deterministic UUID5 from chunk identity fields."""
        identity = "|".join(
            [
                str(payload.get("source", "")),
                str(payload.get("chapter", "")),
                str(payload.get("quest_id", "")),
                str(payload.get("title", "")),
                str(payload.get("section", "")),
                str(payload.get("chunk_index", 0)),
            ]
        )
        return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))

    @classmethod
    def build_point(
        cls,
        payload: dict[str, Any],
        vector: list[float],
        *,
        sparse_vector: SparseVector | None = None,
        point_id: str | None = None,
    ) -> PointStruct:
        """Create a Qdrant PointStruct with dense (and optional BM25 sparse) vectors."""
        resolved_id = point_id or cls.generate_point_id(payload)
        point_vector: list[float] | dict[str, list[float] | SparseVector]
        if sparse_vector is not None:
            point_vector = {
                DENSE_VECTOR_NAME: vector,
                SPARSE_VECTOR_NAME: sparse_vector,
            }
        else:
            point_vector = vector
        return PointStruct(id=resolved_id, vector=point_vector, payload=payload)  # type: ignore

    @classmethod
    def build_points(
        cls,
        items: Sequence[tuple[dict[str, Any], list[float]] | tuple[dict[str, Any], list[float], SparseVector]],
    ) -> list[PointStruct]:
        """Convert (payload, dense_vector[, sparse_vector]) tuples into PointStruct objects."""
        points: list[PointStruct] = []
        for item in items:
            if len(item) == 3:
                payload, dense_vec, sparse_vec = item
                points.append(cls.build_point(payload, dense_vec, sparse_vector=sparse_vec))
            else:
                payload, dense_vec = item
                points.append(cls.build_point(payload, dense_vec))
        return points

    def delete_collection(self) -> bool:
        """Delete the Qdrant collection if it exists. Return True if deleted."""
        if not self.client.collection_exists(self.collection_name):
            return False
        self.client.delete_collection(self.collection_name)
        return True

    def ensure_collection(self, vector_size: int) -> None:
        """Create a dense-only Qdrant collection if it does not already exist."""
        if self.client.collection_exists(self.collection_name):
            return
        distance = DISTANCE_MAP.get(self.config.distance.lower(), Distance.COSINE)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=distance),
            hnsw_config=HnswConfigDiff(
                m=self.config.hnsw_m,
                ef_construct=self.config.hnsw_ef_construct,
            ),
            optimizers_config=OptimizersConfigDiff(indexing_threshold=1000),
        )

    def ensure_collection_bm25(self, vector_size: int) -> None:
        """Create a hybrid Qdrant collection with named dense + BM25 (Modifier.IDF) sparse vectors."""
        if self.client.collection_exists(self.collection_name):
            return
        distance = DISTANCE_MAP.get(self.config.distance.lower(), Distance.COSINE)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(size=vector_size, distance=distance),
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF),
            },
            hnsw_config=HnswConfigDiff(
                m=self.config.hnsw_m,
                ef_construct=self.config.hnsw_ef_construct,
            ),
            optimizers_config=OptimizersConfigDiff(indexing_threshold=1000),
        )

    def recreate_collection(self, vector_size: int) -> None:
        """Delete existing collection (if any) and create a fresh dense-only collection."""
        self.delete_collection()
        self.ensure_collection(vector_size)

    def recreate_collection_bm25(self, vector_size: int) -> None:
        """Delete existing collection (if any) and create a fresh hybrid (dense + BM25) collection."""
        self.delete_collection()
        self.ensure_collection_bm25(vector_size)

    def create_payload_indexes(
        self,
        fields: Mapping[str, PayloadSchemaType] | Sequence[str] | None = None,
    ) -> None:
        """Create Qdrant payload indexes for metadata filtering."""
        if fields is None:
            schema_map: Mapping[str, PayloadSchemaType] = DEFAULT_PAYLOAD_INDEXES
        elif isinstance(fields, Mapping):
            schema_map = fields
        else:
            schema_map = {name: PayloadSchemaType.KEYWORD for name in fields}

        for field_name, field_schema in schema_map.items():
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )

    def upsert_points(
        self,
        points: Sequence[PointStruct],
        batch_size: int = 128,
    ) -> int:
        """Upsert PointStruct objects into the collection in batches."""
        total = 0
        for start in range(0, len(points), batch_size):
            batch = list(points[start : start + batch_size])
            self.client.upsert(collection_name=self.collection_name, points=batch)
            total += len(batch)
        return total
