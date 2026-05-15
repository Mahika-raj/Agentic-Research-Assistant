"""Build and manage the Qdrant vector index for paper chunks."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from tqdm import tqdm

from src.rag.chunk import Chunk, ChunkConfig, chunk_paper

PARSED_DIR = Path("data/parsed")
QDRANT_PATH = ".qdrant"
COLLECTION = "papers"
# fastembed ships the ONNX export of the same model, producing identical 384-dim vectors.
# sentence-transformers requires torch, which has no Python 3.13 wheel for macOS x86_64.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def get_client() -> QdrantClient:
    return QdrantClient(path=QDRANT_PATH)


def _ensure_collection(client: QdrantClient, rebuild: bool) -> None:
    existing = {c.name for c in client.get_collections().collections}
    if rebuild and COLLECTION in existing:
        client.delete_collection(COLLECTION)
        existing.discard(COLLECTION)
    if COLLECTION not in existing:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


def build_index(config: ChunkConfig, batch_size: int = 64, rebuild: bool = True) -> None:
    start = time.perf_counter()

    client = get_client()
    _ensure_collection(client, rebuild)

    model = TextEmbedding(EMBEDDING_MODEL)

    paths = sorted(PARSED_DIR.glob("*.json"))
    if not paths:
        print("No parsed JSONs found in data/parsed/. Run the ingest + parse steps first.")
        return

    all_chunks: list[Chunk] = []
    for path in tqdm(paths, desc="Chunking papers"):
        with path.open() as f:
            doc = json.load(f)
        all_chunks.extend(chunk_paper(doc, config))

    paper_count = len(paths)
    chunk_count = len(all_chunks)

    for batch_start in tqdm(range(0, chunk_count, batch_size), desc="Embedding & upserting"):
        batch = all_chunks[batch_start : batch_start + batch_size]
        texts = [c.text for c in batch]
        # fastembed returns a generator of numpy arrays
        vectors = list(model.embed(texts))

        points = [
            PointStruct(
                id=abs(hash(c.id)) % (2**63),
                vector=vectors[i].tolist(),
                payload={
                    "chunk_id": c.id,
                    "arxiv_id": c.arxiv_id,
                    "section": c.section,
                    "position": c.position,
                    "text": c.text,
                    **c.metadata,
                },
            )
            for i, c in enumerate(batch)
        ]
        client.upsert(collection_name=COLLECTION, points=points)

    elapsed = time.perf_counter() - start
    print(f"\nIndex built in {elapsed:.1f}s")
    print(f"  Papers indexed : {paper_count}")
    print(f"  Chunks indexed : {chunk_count}")
    print(f"  Collection     : {COLLECTION} @ {QDRANT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Qdrant vector index from parsed papers.")
    sub = parser.add_subparsers(dest="command")

    build_cmd = sub.add_parser("build", help="Build the index.")
    build_cmd.add_argument("--strategy", choices=["fixed", "semantic"], default="semantic")
    build_cmd.add_argument("--chunk-size", type=int, default=512)
    build_cmd.add_argument("--overlap", type=int, default=50)
    build_cmd.add_argument("--batch-size", type=int, default=64)
    build_cmd.add_argument(
        "--no-rebuild",
        action="store_true",
        help="Skip deleting the existing collection (add-only).",
    )

    args = parser.parse_args()

    if args.command == "build":
        config = ChunkConfig(
            strategy=args.strategy,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
        build_index(config, batch_size=args.batch_size, rebuild=not args.no_rebuild)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
