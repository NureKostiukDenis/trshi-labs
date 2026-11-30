import argparse

from src.config import load_config
from src.index.encoder.bm25enc import BM25Encoder
from src.index.sentece_indexig import (
    encode_chunks_jsonl_with_bm25,
    load_model,
)
from src.index.vectorization import QdrantVectorizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Index GTNH chunks into Qdrant (dense + BM25).")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the Qdrant collection from scratch before indexing.",
    )
    args = parser.parse_args()

    cfg = load_config()
    idx_cfg = cfg.index

    model = load_model(idx_cfg.model_name, device=idx_cfg.device)
    bm25_encoder = BM25Encoder()
    dim = model.get_embedding_dimension()

    if dim is None:
        dim = 512

    print(f"Loaded model '{idx_cfg.model_name}' (dim={dim}, device={model.device}) + BM25Encoder (Snowball)")

    vectorizer = QdrantVectorizer(cfg.qdrant)
    if args.recreate:
        vectorizer.recreate_collection_bm25(vector_size=dim)
    else:
        vectorizer.ensure_collection_bm25(vector_size=dim)
    vectorizer.create_payload_indexes()

    total_upserted = 0
    for filename in idx_cfg.chunk_files:
        chunk_path = cfg.chunks_dir / filename
        if not chunk_path.exists():
            print(f"Skipping missing file: {chunk_path}")
            continue

        encoded = encode_chunks_jsonl_with_bm25(
            model,
            bm25_encoder,
            chunk_path,
            batch_size=idx_cfg.batch_size,
            normalize_embeddings=idx_cfg.normalize_embeddings,
            show_progress_bar=True,
        )
        points = vectorizer.build_points(encoded)
        upserted = vectorizer.upsert_points(points)
        total_upserted += upserted
        print(f"Upserted {upserted} hybrid points from {chunk_path} into '{vectorizer.collection_name}'")

    print(f"Total upserted points: {total_upserted}")


if __name__ == "__main__":
    main()
