
from __future__ import annotations

"""Document-scoped hybrid retrieval, separate from the frozen Phase 6 pipeline.

This module intentionally does not modify global retrieval or benchmark artifacts.
BM25 and dense candidates are selected only from chunks belonging to the requested
document before reciprocal-rank fusion.
"""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = PROJECT_ROOT / "outputs" / "bm25_benchmark_corpus.json"
DEFAULT_EMBEDDINGS = (
    PROJECT_ROOT / "outputs" / "dense_benchmark_embeddings_bge_base_en_v1_5.npz"
)
DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")

IDENTITY_QUERY = re.compile(
    r"\b(?:"
    r"(?:contract|document|agreement)\s+(?:name|title)|"
    r"name\s+of\s+(?:(?:this|the|that)\s+)?"
    r"(?:contract|document|agreement)|"
    r"(?:what\s+is|what's|identify)\s+"
    r"(?:the\s+)?(?:name|title)\s+of\s+"
    r"(?:(?:this|the|that)\s+)?"
    r"(?:contract|document|agreement)"
    r")\b",
    re.IGNORECASE,
)

# Preliminary heading detector for known title patterns.
# Extend only after validating against additional documents.
TITLE_HEADING = re.compile(
    r"\b(?:"
    r"(?:hosting\s+and\s+management\s+agreement)|"
    r"(?:escrow\s+agreement)|"
    r"(?:limited\s+power\s+of\s+attorney)|"
    r"(?:licen[cs]e\s+agreement)|"
    r"(?:service[s]?\s+agreement)|"
    r"(?:sponsorship\s+agreement)"
    r")\b",
    re.IGNORECASE,
)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def _load_chunks(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = (
        data.get("chunks", data.get("corpus"))
        if isinstance(data, dict)
        else data
    )
    if not isinstance(chunks, list) or not chunks:
        raise ValueError(f"Expected a non-empty chunk list in {path}")

    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()

    for i, item in enumerate(chunks):
        if not isinstance(item, dict):
            raise ValueError(f"Chunk {i} must be an object")

        chunk_id = item.get("chunk_id")
        document_id = item.get("document_id")
        text = item.get("text")

        if not all(
            isinstance(value, str) and value.strip()
            for value in (chunk_id, document_id, text)
        ):
            raise ValueError(
                f"Chunk {i} needs non-empty chunk_id, document_id, and text"
            )

        if chunk_id in seen:
            raise ValueError(f"Duplicate chunk_id: {chunk_id}")

        seen.add(chunk_id)
        normalized.append(
            {
                **item,
                "chunk_id": chunk_id,
                "document_id": document_id,
                "text": re.sub(r"\s+", " ", text).strip(),
            }
        )

    return normalized


class ScopedHybridRetriever:
    """Hybrid search over one contract at a time, using existing Phase 6 embeddings."""

    def __init__(
        self,
        corpus_path: str | Path = DEFAULT_CORPUS,
        embeddings_path: str | Path = DEFAULT_EMBEDDINGS,
        model_name: str = DEFAULT_MODEL,
        model: Any | None = None,
        chunks: list[dict[str, Any]] | None = None,
        embeddings: np.ndarray | None = None,
    ) -> None:
        # Preserve the existing frozen-file path when no in-memory data
        # is provided. The paired optional arguments support uploaded PDFs.
        if (chunks is None) != (embeddings is None):
            raise ValueError(
                "Provide both in-memory chunks and embeddings, or neither."
            )

        if chunks is None:
            self.corpus = _load_chunks(Path(corpus_path))

            with np.load(embeddings_path, allow_pickle=False) as data:
                if not {"embeddings", "chunk_ids"}.issubset(data.files):
                    raise ValueError(
                        "Embedding NPZ must contain embeddings and chunk_ids"
                    )

                self.embeddings = np.asarray(
                    data["embeddings"],
                    dtype=np.float32,
                )
                self.embedding_ids = [
                    str(value) for value in data["chunk_ids"].tolist()
                ]
        else:
            if not isinstance(chunks, list) or not chunks:
                raise ValueError(
                    "In-memory chunks must be a non-empty list."
                )

            self.corpus = []
            seen_ids: set[str] = set()

            for index, item in enumerate(chunks):
                if not isinstance(item, dict):
                    raise ValueError(
                        f"In-memory chunk {index} must be an object."
                    )

                chunk_id = item.get("chunk_id")
                document_id = item.get("document_id")
                text = item.get("text")

                if not all(
                    isinstance(value, str) and value.strip()
                    for value in (chunk_id, document_id, text)
                ):
                    raise ValueError(
                        f"In-memory chunk {index} needs non-empty "
                        "chunk_id, document_id, and text."
                    )

                if chunk_id in seen_ids:
                    raise ValueError(
                        f"Duplicate in-memory chunk_id: {chunk_id}"
                    )
                seen_ids.add(chunk_id)

                self.corpus.append(
                    {
                        **item,
                        "text": re.sub(r"\s+", " ", text).strip(),
                    }
                )

            self.embeddings = np.asarray(
                embeddings,
                dtype=np.float32,
            )
            self.embedding_ids = [
                chunk["chunk_id"] for chunk in self.corpus
            ]

        corpus_ids = [chunk["chunk_id"] for chunk in self.corpus]

        if (
            self.embeddings.ndim != 2
            or len(self.embeddings) != len(corpus_ids)
        ):
            raise ValueError("Embedding rows do not align with the corpus")

        if self.embedding_ids != corpus_ids:
            raise ValueError(
                "Embedding chunk IDs/order do not exactly match the corpus"
            )

        if not np.isfinite(self.embeddings).all():
            raise ValueError("Embeddings contain non-finite values")

        norms = np.linalg.norm(self.embeddings, axis=1)
        if np.any(norms == 0):
            raise ValueError("Embeddings contain zero vectors")

        self.embeddings = self.embeddings / norms[:, None]
        self._position = {
            chunk_id: index
            for index, chunk_id in enumerate(corpus_ids)
        }
        self.model = model or SentenceTransformer(model_name)
        self.model_name = model_name
        self._bm25_by_document: dict[str, BM25Okapi] = {}

    def search(
        self,
        query: str,
        document_id: str,
        *,
        bm25_top_k: int = 50,
        dense_top_k: int = 50,
        final_top_k: int = 10,
        rrf_k: float = 60.0,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string")

        if min(bm25_top_k, dense_top_k, final_top_k) < 1 or rrf_k <= 0:
            raise ValueError("top-k values and rrf_k must be positive")

        # Scope first: no chunk from another document enters either retriever.
        scoped = [
            chunk
            for chunk in self.corpus
            if chunk["document_id"] == document_id
        ]

        if not scoped:
            raise ValueError(
                f"No chunks found for document_id={document_id!r}"
            )

        bm25 = self._bm25_by_document.get(document_id)
        if bm25 is None:
            tokenized = [tokenize(chunk["text"]) for chunk in scoped]
            bm25 = BM25Okapi(tokenized)
            self._bm25_by_document[document_id] = bm25
        query_tokens = tokenize(query)

        bm25_scores = (
            bm25.get_scores(query_tokens)
            if query_tokens
            else np.zeros(len(scoped))
        )

        bm25_order = sorted(
            range(len(scoped)),
            key=lambda index: (-float(bm25_scores[index]), index),
        )[: min(bm25_top_k, len(scoped))]

        bm25_results = [
            {
                "chunk_id": scoped[index]["chunk_id"],
                "rank": rank,
                "score": float(bm25_scores[index]),
                **scoped[index],
            }
            for rank, index in enumerate(bm25_order, start=1)
        ]

        query_vec = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vec = np.asarray(query_vec, dtype=np.float32)

        if query_vec.shape != (1, self.embeddings.shape[1]):
            raise ValueError(
                f"Query embedding shape {query_vec.shape} is incompatible "
                "with corpus embeddings"
            )

        scoped_positions = [
            self._position[chunk["chunk_id"]]
            for chunk in scoped
        ]
        dense_scores = self.embeddings[scoped_positions] @ query_vec[0]

        dense_order = sorted(
            range(len(scoped)),
            key=lambda index: (-float(dense_scores[index]), index),
        )[: min(dense_top_k, len(scoped))]

        dense_results = [
            {
                "chunk_id": scoped[index]["chunk_id"],
                "rank": rank,
                "score": float(dense_scores[index]),
                **scoped[index],
            }
            for rank, index in enumerate(dense_order, start=1)
        ]

        from src.retrieval.rrf_fusion import rrf_fuse

        fused = rrf_fuse(
            bm25_results,
            dense_results,
            rrf_k=rrf_k,
            top_k=final_top_k,
        )

        by_id = {chunk["chunk_id"]: chunk for chunk in scoped}
        results: list[dict[str, Any]] = []

        for item in fused:
            result = {**by_id[item["chunk_id"]], **item}
            result.update(
                retrieval_scope="document",
                scope_document_id=document_id,
                eligible_document_chunk_count=len(scoped),
            )

            if result["document_id"] != document_id:
                raise AssertionError(
                    "Scoped retrieval returned a cross-document result"
                )

            results.append(result)

        
        if IDENTITY_QUERY.search(query):
            # For identity queries, prefer a recognized heading at the
            # beginning of a chunk. Do not promote a chunk merely because
            # it mentions another agreement later in its text.
            title_candidates = []

            for chunk in scoped:
                text_start = chunk["text"][:300].lstrip()
                heading_match = TITLE_HEADING.match(text_start)

                if heading_match:
                    title_candidates.append(chunk)

            if title_candidates:
                preferred_chunk = min(
                    title_candidates,
                    key=lambda chunk: (
                        self._position[chunk["chunk_id"]],
                        chunk["chunk_id"],
                    ),
                )
            else:
                # The corpus may start with a schedule or an exhibit,
                # so this is a fallback rather than a verified title.
                preferred_chunk = min(
                    scoped,
                    key=lambda chunk: (
                        self._position[chunk["chunk_id"]],
                        chunk["chunk_id"],
                    ),
                )

            preferred_id = preferred_chunk["chunk_id"]
            result_by_id = {
                item["chunk_id"]: item for item in results
            }

            
            if preferred_id not in result_by_id:
                preferred_result = dict(preferred_chunk)

                # This fallback was selected by the identity-query heuristic,
                # not by the BM25/dense fused ranking.
                preferred_result.update(
                    rrf_score=0.0,
                    bm25_rank=None,
                    bm25_score=None,
                    dense_rank=None,
                    dense_score=None,
                    metadata=dict(preferred_chunk),
                    retrieval_scope="document",
                    scope_document_id=document_id,
                    eligible_document_chunk_count=len(scoped),
                )

                result_by_id[preferred_id] = preferred_result


            # Promote the preferred chunk without removing other results.
            results = [result_by_id[preferred_id]] + [
                item
                for item in results
                if item["chunk_id"] != preferred_id
            ]
            results = results[:final_top_k]

            for rank, item in enumerate(results, start=1):
                item["rank"] = rank

            if any(
                item.get("document_id") != document_id
                for item in results
            ):
                raise AssertionError(
                    "Identity retrieval returned a cross-document result"
                )
        return results
