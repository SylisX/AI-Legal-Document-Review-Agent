"""Independent search over the frozen CUAD test corpus for comparison only.

This retriever is deliberately separate from ``ScopedHybridRetriever``. It
returns reference passages and corpus provenance; its results are not review
evidence, claims, risk findings, or inputs to ``/verify``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.retrieval.rrf_fusion import rrf_fuse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = PROJECT_ROOT / "outputs" / "bm25_benchmark_corpus.json"
DEFAULT_EMBEDDINGS = (
    PROJECT_ROOT / "outputs" / "dense_benchmark_embeddings_bge_base_en_v1_5.npz"
)
DEFAULT_SCHEMA = PROJECT_ROOT / "outputs" / "benchmark_schema.json"
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
CORPUS_LABEL = "CUAD held-out test corpus"


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


class GlobalCorpusRetriever:
    """Hybrid search over the frozen benchmark test corpus, without LLM calls."""

    def __init__(
        self,
        *,
        corpus_path: str | Path = DEFAULT_CORPUS,
        embeddings_path: str | Path = DEFAULT_EMBEDDINGS,
        schema_path: str | Path = DEFAULT_SCHEMA,
        model: Any | None = None,
        chunks: list[dict[str, Any]] | None = None,
        embeddings: np.ndarray | None = None,
        document_titles: dict[str, str] | None = None,
    ) -> None:
        if (chunks is None) != (embeddings is None):
            raise ValueError("Provide both chunks and embeddings, or neither.")

        if chunks is None:
            corpus_data = json.loads(
                Path(corpus_path).read_text(encoding="utf-8")
            )
            if not isinstance(corpus_data, dict) or corpus_data.get("split") != "test":
                raise ValueError("Global comparison requires the frozen test split.")
            chunks = corpus_data.get("chunks")
            if not isinstance(chunks, list) or not chunks:
                raise ValueError("The frozen test corpus contains no chunks.")

            with np.load(embeddings_path, allow_pickle=False) as data:
                if not {"embeddings", "chunk_ids"}.issubset(data.files):
                    raise ValueError("Embedding archive needs embeddings and chunk_ids.")
                embeddings = np.asarray(data["embeddings"], dtype=np.float32)
                embedding_ids = [str(value) for value in data["chunk_ids"].tolist()]

            schema_data = json.loads(
                Path(schema_path).read_text(encoding="utf-8")
            )
            if not isinstance(schema_data, dict) or not isinstance(schema_data.get("documents"), list):
                raise ValueError("Benchmark schema has no document-title map.")
            documents = schema_data.get("documents", [])
            document_titles = {
                item["document_id"]: item.get("title", item["document_id"])
                for item in documents
                if isinstance(item, dict) and isinstance(item.get("document_id"), str)
            }
        else:
            embedding_ids = [str(item.get("chunk_id", "")) for item in chunks]
            document_titles = document_titles or {}

        assert chunks is not None and embeddings is not None
        normalized: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, item in enumerate(chunks):
            chunk_id = item.get("chunk_id")
            document_id = item.get("document_id")
            text = item.get("text")
            if not all(isinstance(value, str) and value.strip() for value in (chunk_id, document_id, text)):
                raise ValueError(f"Corpus chunk {index} is missing its ID, document, or text.")
            if chunk_id in seen:
                raise ValueError(f"Duplicate corpus chunk ID: {chunk_id}")
            seen.add(chunk_id)
            normalized.append({**item, "text": re.sub(r"\s+", " ", text).strip()})

        corpus_ids = [item["chunk_id"] for item in normalized]
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(normalized):
            raise ValueError("Embedding rows do not align with global corpus chunks.")
        if embedding_ids != corpus_ids:
            raise ValueError("Embedding IDs/order do not align with global corpus chunks.")
        if not np.isfinite(vectors).all():
            raise ValueError("Global corpus embeddings contain non-finite values.")
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms == 0):
            raise ValueError("Global corpus embeddings contain zero vectors.")

        self.corpus = normalized
        self.embeddings = vectors / norms[:, None]
        self.document_titles = document_titles or {}
        self.model = model
        self.bm25 = BM25Okapi([_tokenize(item["text"]) for item in normalized])
        self._position = {item["chunk_id"]: index for index, item in enumerate(normalized)}
        self.document_count = len({item["document_id"] for item in normalized})

    def search(self, query: str, *, top_k: int = 5) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not 1 <= top_k <= 10:
            raise ValueError("top_k must be between 1 and 10")
        if self.model is None:
            raise RuntimeError("A query embedding model is required.")

        tokens = _tokenize(query)
        bm25_scores = self.bm25.get_scores(tokens) if tokens else np.zeros(len(self.corpus))
        bm25_indices = sorted(
            range(len(self.corpus)),
            key=lambda index: (-float(bm25_scores[index]), self.corpus[index]["chunk_id"]),
        )[: min(50, len(self.corpus))]
        bm25_results = [
            {"chunk_id": self.corpus[index]["chunk_id"], "rank": rank, "score": float(bm25_scores[index])}
            for rank, index in enumerate(bm25_indices, start=1)
        ]

        query_vector = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        query_vector = np.asarray(query_vector, dtype=np.float32)
        if query_vector.shape != (1, self.embeddings.shape[1]):
            raise ValueError("Query embedding shape is incompatible with the frozen corpus.")
        dense_scores = self.embeddings @ query_vector[0]
        dense_indices = sorted(
            range(len(self.corpus)),
            key=lambda index: (-float(dense_scores[index]), self.corpus[index]["chunk_id"]),
        )[: min(50, len(self.corpus))]
        dense_results = [
            {"chunk_id": self.corpus[index]["chunk_id"], "rank": rank, "score": float(dense_scores[index])}
            for rank, index in enumerate(dense_indices, start=1)
        ]

        fused = rrf_fuse(
            bm25_results,
            dense_results,
            top_k=min(len(self.corpus), max(50, top_k * 10)),
        )
        by_id = {item["chunk_id"]: item for item in self.corpus}
        selected: list[dict[str, Any]] = []
        seen_documents: set[str] = set()
        for ranked in fused:
            chunk = by_id[ranked["chunk_id"]]
            document_id = chunk["document_id"]
            if document_id in seen_documents:
                continue
            seen_documents.add(document_id)
            selected.append(
                {
                    "rank": len(selected) + 1,
                    "chunk_id": chunk["chunk_id"],
                    "document_id": document_id,
                    "document_title": self.document_titles.get(document_id, document_id),
                    "paragraph_index": chunk.get("paragraph_index"),
                    "text": chunk["text"],
                    "retrieval_methods": [
                        name
                        for name, rank_key in (("BM25", "bm25_rank"), ("Dense", "dense_rank"))
                        if ranked.get(rank_key) is not None
                    ],
                }
            )
            if len(selected) >= top_k:
                break

        return {
            "mode": "global_corpus_reference",
            "contract_evidence": False,
            "used_for_contract_claims_or_verification": False,
            "corpus": {
                "name": CORPUS_LABEL,
                "split": "held-out test",
                "document_count": self.document_count,
                "chunk_count": len(self.corpus),
            },
            "examples": selected,
            "limitations": [
                "Retrieved passages are contextual examples, not evidence about the uploaded contract.",
                "This curated benchmark subset is not a representative market sample or legal standard.",
                "Rank reflects query similarity; it does not measure prevalence, adequacy, or legal correctness.",
            ],
        }


_instance: GlobalCorpusRetriever | None = None
_instance_lock = Lock()


def get_global_corpus_retriever() -> GlobalCorpusRetriever:
    """Load the frozen comparison index once, reusing the process embedding model."""
    global _instance
    with _instance_lock:
        if _instance is None:
            from src.pipeline.runtime_cache import get_embedding_model

            _instance = GlobalCorpusRetriever(model=get_embedding_model())
        return _instance
