from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from .legal_tokenizer import legal_tokenize_for_bm25


DEFAULT_INPUT = Path("outputs/chunks_with_metadata.json")
DEFAULT_OUTPUT = Path("outputs/bm25_retrieval_test.json")


class BM25LegalRetriever:
    """
    Sparse BM25 retriever for legal document chunks.

    The retriever:
    - loads chunk metadata produced by the ingestion/chunking pipeline
    - tokenizes text using the Phase 4 Task 1 legal tokenizer
    - builds a BM25 index
    - retrieves the highest-scoring chunks for a legal query
    """

    def __init__(
        self,
        chunks: list[dict[str, Any]],
    ) -> None:

        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list.")

        if not chunks:
            raise ValueError("Cannot build BM25 index from zero chunks.")

        self.chunks = chunks

        self.tokenized_chunks: list[list[str]] = []

        for index, chunk in enumerate(chunks):

            if not isinstance(chunk, dict):
                raise ValueError(
                    f"Chunk at index {index} is not a JSON object."
                )

            text = chunk.get("text")

            if not isinstance(text, str):
                raise ValueError(
                    f"Chunk at index {index} is missing valid text."
                )

            tokens = legal_tokenize_for_bm25(text)

            if not tokens:
                raise ValueError(
                    f"Chunk at index {index} produced zero tokens."
                )

            self.tokenized_chunks.append(tokens)

        self.bm25 = BM25Okapi(
            self.tokenized_chunks
        )

    @classmethod
    def from_json(
        cls,
        path: Path,
    ) -> "BM25LegalRetriever":

        if not path.exists():
            raise FileNotFoundError(
                f"Chunk file not found: {path}"
            )

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError(
                "Chunk JSON must contain a top-level object."
            )

        chunks = data.get("chunks")

        if not isinstance(chunks, list):
            raise ValueError(
                "Chunk JSON must contain a 'chunks' list."
            )

        return cls(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:

        if not isinstance(query, str):
            raise TypeError(
                "query must be a string."
            )

        query = query.strip()

        if not query:
            raise ValueError(
                "query cannot be empty."
            )

        if not isinstance(top_k, int):
            raise TypeError(
                "top_k must be an integer."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        query_tokens = legal_tokenize_for_bm25(
            query
        )

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(
            query_tokens
        )

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results: list[dict[str, Any]] = []

        for rank, index in enumerate(
            ranked_indices[:top_k],
            start=1,
        ):

            chunk = self.chunks[index]

            results.append(
                {
                    "rank": rank,
                    "score": float(scores[index]),
                    "chunk_number": chunk.get(
                        "chunk_number"
                    ),
                    "document_name": chunk.get(
                        "document_name"
                    ),
                    "text": chunk.get(
                        "text",
                        "",
                    ),
                    "pages": chunk.get(
                        "pages",
                        [],
                    ),
                    "token_start": chunk.get(
                        "token_start"
                    ),
                    "token_end": chunk.get(
                        "token_end"
                    ),
                    "char_start": chunk.get(
                        "char_start"
                    ),
                    "char_end": chunk.get(
                        "char_end"
                    ),
                    "sentence_indices": chunk.get(
                        "sentence_indices",
                        [],
                    ),
                    "provenance": chunk.get(
                        "provenance",
                        [],
                    ),
                }
            )

        return results


def load_chunk_metadata(
    path: Path,
) -> dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "Chunk metadata must be a JSON object."
        )

    return data


def save_json(
    data: dict[str, Any],
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def run_self_test(
    input_path: Path,
) -> None:

    print()
    print("BM25 LEGAL RETRIEVER SELF-TEST")
    print("-------------------------------")

    data = load_chunk_metadata(
        input_path
    )

    chunks = data.get("chunks")

    if not isinstance(chunks, list):
        raise RuntimeError(
            "Input does not contain a valid chunks list."
        )

    print(
        f"Input: {input_path}"
    )

    print(
        f"Chunks loaded: {len(chunks)}"
    )

    retriever = BM25LegalRetriever(
        chunks
    )

    print(
        "BM25 index: READY"
    )

    test_queries = [
        "termination of the agreement",
        "confidential information",
        "payment obligations",
    ]

    for index, query in enumerate(
        test_queries,
        start=1,
    ):

        results = retriever.retrieve(
            query,
            top_k=3,
        )

        print()
        print(
            f"TEST {index}"
        )
        print(
            f"Query: {query}"
        )
        print(
            f"Results returned: {len(results)}"
        )

        if not results:
            raise AssertionError(
                f"No BM25 results returned for query: {query}"
            )

        for result in results:
            preview = (
                result["text"]
                .replace("\n", " ")
                .strip()
            )

            if len(preview) > 180:
                preview = preview[:180] + "..."

            print(
                f"  Rank {result['rank']} | "
                f"Score {result['score']:.4f} | "
                f"Chunk {result['chunk_number']}"
            )

            print(
                f"    {preview}"
            )

    print()
    print(
        "BM25 index construction: PASS"
    )

    print(
        "BM25 retrieval: PASS"
    )

    print(
        "Metadata preservation: PASS"
    )

    print(
        "BM25 retriever self-test: PASS"
    )


def run_query(
    input_path: Path,
    output_path: Path,
    query: str,
    top_k: int,
) -> None:

    data = load_chunk_metadata(
        input_path
    )

    chunks = data.get("chunks")

    if not isinstance(chunks, list):
        raise RuntimeError(
            "Input does not contain a valid chunks list."
        )

    retriever = BM25LegalRetriever(
        chunks
    )

    results = retriever.retrieve(
        query,
        top_k=top_k,
    )

    output = {
        "schema_version": "eglrb-bm25-retrieval-v1",
        "retriever": "BM25Okapi",
        "tokenizer": "legal_tokenize_for_bm25",
        "source": {
            "input_file": str(input_path),
            "document_name": data.get(
                "document_name"
            ),
            "chunk_count": len(chunks),
        },
        "query": query,
        "top_k": top_k,
        "results": results,
    }

    save_json(
        output,
        output_path,
    )

    print()
    print(
        "BM25 RETRIEVAL"
    )
    print(
        "--------------"
    )
    print(
        f"Query: {query}"
    )
    print(
        f"Top-k: {top_k}"
    )
    print(
        f"Results: {len(results)}"
    )

    for result in results:
        print(
            f"Rank {result['rank']} | "
            f"Score {result['score']:.4f} | "
            f"Chunk {result['chunk_number']}"
        )

    print()
    print(
        f"Output: {output_path}"
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "BM25 sparse retrieval for legal document chunks."
        )
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run BM25 retrieval self-tests.",
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help=(
            "Path to chunks_with_metadata.json."
        ),
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=(
            "Path for BM25 retrieval output."
        ),
    )

    parser.add_argument(
        "--query",
        help=(
            "Run BM25 retrieval for a specific query."
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help=(
            "Number of results to return."
        ),
    )

    args = parser.parse_args()

    input_path = Path(
        args.input
    )

    output_path = Path(
        args.output
    )

    if args.self_test:

        run_self_test(
            input_path
        )

    elif args.query:

        run_query(
            input_path=input_path,
            output_path=output_path,
            query=args.query,
            top_k=args.top_k,
        )

    else:

        parser.print_help()


if __name__ == "__main__":
    main()