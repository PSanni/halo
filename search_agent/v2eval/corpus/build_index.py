"""
Ingest docs.jsonl into a firnflow namespace (or FAISS fallback).

Usage:
    python corpus/build_index.py --corpus musique
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Iterator

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DATA_ROOT = pathlib.Path(__file__).parents[1] / "data"
EMBEDDER_MODEL = "Qwen/Qwen3-Embedding-0.6B"
BATCH_SIZE = 32


def _iter_docs(docs_path: pathlib.Path) -> Iterator[dict]:
    with open(docs_path) as f:
        for line in f:
            yield json.loads(line)


def build_faiss_index(
    corpus: str,
    data_root: pathlib.Path = DATA_ROOT,
    doc_limit: int | None = None,
    use_gpu: bool = False,
) -> None:
    """FAISS-based index (used when firn is unavailable or for local dev)."""
    import faiss

    out_dir = data_root / corpus
    docs_path = out_dir / "docs.jsonl"
    index_path = out_dir / "embeddings.faiss"
    mapping_path = out_dir / "docid_to_row.json"

    # GPU embedding: move model to CUDA and increase batch size
    device = "cuda" if use_gpu else "cpu"
    model = SentenceTransformer(EMBEDDER_MODEL, device=device)
    model.max_seq_length = 1024
    batch_size = BATCH_SIZE * 4 if use_gpu else BATCH_SIZE

    docs = list(_iter_docs(docs_path))
    if doc_limit:
        docs = docs[:doc_limit]
        print(f"Limiting to {doc_limit:,} docs for testing.")
    doc_ids = [d["doc_id"] for d in docs]
    texts = [d["text"] for d in docs]

    print(f"Embedding {len(texts):,} docs with {EMBEDDER_MODEL} on {device.upper()}...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    dim = embeddings.shape[1]
    cpu_index = faiss.IndexFlatIP(dim)  # inner product = cosine for normalized vecs

    if use_gpu:
        print("Building FAISS index on GPU...")
        res = faiss.StandardGpuResources()
        gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
        gpu_index.add(embeddings)
        # always save as CPU index (portable, no GPU needed at query time)
        index = faiss.index_gpu_to_cpu(gpu_index)
    else:
        cpu_index.add(embeddings)
        index = cpu_index

    faiss.write_index(index, str(index_path))

    docid_to_row = {doc_id: i for i, doc_id in enumerate(doc_ids)}
    with open(mapping_path, "w") as f:
        json.dump(docid_to_row, f)

    # also store texts for retrieval
    texts_path = out_dir / "texts.jsonl"
    with open(texts_path, "w") as f:
        for doc in docs:
            f.write(json.dumps({"doc_id": doc["doc_id"], "text": doc["text"], "title": doc.get("title", "")}) + "\n")

    print(f"FAISS index written to {index_path}")
    print(f"ID map written to {mapping_path}")


def build_firn_index(corpus: str, data_root: pathlib.Path = DATA_ROOT, firn_dir: str | None = None) -> None:
    """Ingest into a local firnflow namespace via the firn Python package."""
    try:
        import firn as fn
    except ImportError:
        raise ImportError("firn not installed; run `pip install firn` or use --backend faiss")

    out_dir = data_root / corpus
    docs_path = out_dir / "docs.jsonl"
    mapping_path = out_dir / "docid_to_row.json"

    storage = firn_dir or str(out_dir / "firn_store")
    model = SentenceTransformer(EMBEDDER_MODEL)

    client = fn.Client(storage_uri=f"file://{storage}")
    ns = client.namespace(corpus)

    docs = list(_iter_docs(docs_path))
    texts = [d["text"] for d in docs]

    print(f"Embedding {len(texts):,} docs...")
    embeddings = model.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=True, normalize_embeddings=True)

    print("Upserting into firn namespace...")
    records = []
    for doc, emb in zip(docs, embeddings):
        records.append({
            "id": doc["doc_id"],
            "vector": emb.tolist(),
            "payload": {"text": doc["text"], "title": doc.get("title", "")},
        })

    for i in tqdm(range(0, len(records), BATCH_SIZE), desc="Upserting"):
        ns.upsert(records[i : i + BATCH_SIZE])

    docid_to_row = {d["doc_id"]: i for i, d in enumerate(docs)}
    with open(mapping_path, "w") as f:
        json.dump(docid_to_row, f)

    print(f"firn namespace '{corpus}' built at {storage}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="musique")
    parser.add_argument("--backend", choices=["faiss", "firn"], default="faiss")
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    parser.add_argument("--firn-dir", default=None, help="Override firn storage path")
    parser.add_argument("--doc-limit", type=int, default=None, help="Cap number of docs to embed (for testing)")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for embedding and FAISS index building")
    args = parser.parse_args()

    if args.backend == "faiss":
        build_faiss_index(args.corpus, pathlib.Path(args.data_root), doc_limit=args.doc_limit, use_gpu=args.gpu)
    else:
        build_firn_index(args.corpus, pathlib.Path(args.data_root), args.firn_dir)
