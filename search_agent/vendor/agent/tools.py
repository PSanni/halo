"""
Agentic retrieval tool definitions.

  search(query, k)  → list of {doc_id (obfuscated), excerpt, score}
  read(doc_id)      → full document text
  report(ranked_ids)→ terminal action — returns the NDCG score

All doc IDs exposed to the model are obfuscated. The Obfuscator maps them
back to real IDs before scoring.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agent.obfuscation import Obfuscator


EXCERPT_CHARS = 400  # characters to return per doc in search results
EMBEDDER_MODEL = "Qwen/Qwen3-Embedding-0.6B"
_EMBEDDERS: dict = {}


@dataclass
class SearchResult:
    doc_id: str       # obfuscated
    excerpt: str
    score: float


@dataclass
class ToolRegistry:
    """Holds the index and obfuscator; provides callable tools to the rollout loop."""
    corpus: str
    data_root: pathlib.Path
    obfuscator: Obfuscator
    _docs: dict[str, dict] = field(default_factory=dict, init=False)
    _index: Any = field(default=None, init=False)
    _embedder: Any = field(default=None, init=False)
    _doc_ids: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._load_docs()
        self._load_index()

    def _load_docs(self) -> None:
        docs_path = self.data_root / self.corpus / "texts.jsonl"
        if not docs_path.exists():
            docs_path = self.data_root / self.corpus / "docs.jsonl"
        with open(docs_path) as f:
            for line in f:
                d = json.loads(line)
                self._docs[d["doc_id"]] = d
        self._doc_ids = list(self._docs.keys())

    def _load_index(self) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        index_path = self.data_root / self.corpus / "embeddings.faiss"
        mapping_path = self.data_root / self.corpus / "docid_to_row.json"

        self._index = faiss.read_index(str(index_path))
        with open(mapping_path) as f:
            self._docid_to_row: dict[str, int] = json.load(f)
        self._row_to_docid = {v: k for k, v in self._docid_to_row.items()}

        # one embedder per process, shared by every corpus's registry
        if EMBEDDER_MODEL not in _EMBEDDERS:
            model = SentenceTransformer(EMBEDDER_MODEL)
            if str(model.device).startswith("cuda"):
                model.half()   # fp16 queries on GPU: ~2x faster, scores differ only in ~1e-3
            _EMBEDDERS[EMBEDDER_MODEL] = model
        self._embedder = _EMBEDDERS[EMBEDDER_MODEL]

    def search_ids_batch(
        self, queries: list[str], k: int = 10, allowed: list | None = None,
    ) -> list[list[tuple[str, float]]]:
        """Dense search for several queries in one embedding batch.
        Returns (real_doc_id, score) lists, best first. allowed[i], if given and
        not None, is the set of real ids query i may return (a metadata filter).
        Used by the v2 harness (agent/harness.py), which does its own IDs and snippets."""
        emb = self._embedder.encode(list(queries), normalize_embeddings=True).astype(np.float32)
        if not allowed or all(a is None for a in allowed):
            scores, indices = self._index.search(emb, k)
        else:
            rows = []
            for i, a in enumerate(allowed):
                s, ix = self._search_rows(emb[i:i + 1], k, a)
                rows.append((s, ix))
            scores = [s for s, _ in rows]
            indices = [ix for _, ix in rows]
        out = []
        for row_scores, row_idx in zip(scores, indices):
            hits = []
            for score, idx in zip(row_scores, row_idx):
                if idx < 0:
                    continue
                real_id = self._row_to_docid.get(idx)
                if real_id is None or real_id not in self._docs:
                    # index and docs/texts out of sync (e.g. index not rebuilt after
                    # dedup). Skip the stale id instead of crashing the whole run.
                    continue
                hits.append((real_id, float(score)))
            out.append(hits)
        return out

    def _search_rows(self, emb, k: int, allowed_ids) -> tuple:
        """One query restricted to allowed_ids (None = whole index)."""
        import faiss
        if allowed_ids is None:
            s, ix = self._index.search(emb, k)
            return s[0], ix[0]
        rows = np.fromiter((self._docid_to_row[i] for i in allowed_ids if i in self._docid_to_row),
                           dtype=np.int64)
        if rows.size == 0:
            return np.zeros(0, np.float32), np.zeros(0, np.int64)
        try:  # exact: the index skips rows outside the filter (faiss >= 1.7.3)
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(rows))
            s, ix = self._index.search(emb, min(k, rows.size), params=params)
            return s[0], ix[0]
        except (AttributeError, TypeError, RuntimeError):
            # older faiss: over-fetch and keep the allowed rows
            keep = set(rows.tolist())
            s, ix = self._index.search(emb, min(self._index.ntotal, max(k * 50, 1000)))
            pairs = [(a, b) for a, b in zip(s[0], ix[0]) if b in keep][:k]
            return (np.array([a for a, _ in pairs], np.float32),
                    np.array([b for _, b in pairs], np.int64))

    def search_ids(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        return self.search_ids_batch([query], k)[0]

    def doc_list(self) -> list[dict]:
        """Documents (text + metadata such as title) in a stable order."""
        return list(self._docs.values())

    def doc_text(self, real_id: str) -> str | None:
        doc = self._docs.get(real_id)
        return None if doc is None else doc["text"]

    def iter_texts(self):
        for d in self._docs.values():
            yield d["text"]

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        """v1 search: obfuscated IDs + the first EXCERPT_CHARS of each document."""
        results = []
        for real_id, score in self.search_ids(query, k):
            fake_id = self.obfuscator.obfuscate_one(real_id)
            excerpt = self._docs[real_id]["text"][:EXCERPT_CHARS]
            results.append(SearchResult(doc_id=fake_id, excerpt=excerpt, score=score))
        return results

    def read(self, fake_doc_id: str) -> str:
        real_id = self.obfuscator.deobfuscate_one(fake_doc_id)
        doc = self._docs.get(real_id)
        if doc is None:
            return f"[document {fake_doc_id} not found]"
        return doc["text"]

    def format_search_results(self, results: list[SearchResult]) -> str:
        lines = []
        for r in results:
            lines.append(f"[{r.doc_id}] (score={r.score:.3f}) {r.excerpt}")
        return "\n".join(lines)
