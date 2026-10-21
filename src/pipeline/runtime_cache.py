"""Thread-safe process cache for expensive local NLP models."""

from __future__ import annotations

from threading import RLock
from typing import Any, Callable


_LOCK = RLock()
_CACHE: dict[str, Any] = {}


def _get_or_create(key: str, factory: Callable[[], Any]) -> Any:
    with _LOCK:
        model = _CACHE.get(key)
        if model is None:
            model = factory()
            _CACHE[key] = model
        return model


def get_embedding_model() -> Any:
    """Return the shared dense embedding model."""
    from sentence_transformers import SentenceTransformer

    from src.retrieval.scoped_search import DEFAULT_MODEL

    return _get_or_create(
        f"embedding:{DEFAULT_MODEL}",
        lambda: SentenceTransformer(DEFAULT_MODEL),
    )


def get_cross_encoder(device: str) -> Any:
    """Return the shared cross-encoder for the requested device."""
    from src.reranking.cross_encoder_reranker import CrossEncoderReranker

    normalized_device = device.lower()
    return _get_or_create(
        f"cross_encoder:{normalized_device}",
        lambda: CrossEncoderReranker(device=normalized_device),
    )


def get_nli_verifier(device: str) -> Any:
    """Return the shared NLI verifier for the requested device."""
    from src.verification.nli_verifier import NLIVerifier

    normalized_device = device.lower()
    return _get_or_create(
        f"nli:{normalized_device}",
        lambda: NLIVerifier(device=normalized_device),
    )


def get_claim_decomposer() -> Any:
    """Return the shared spaCy dependency parser used for claims."""
    from src.decomposition.claim_decomposer import ClaimDecomposer

    return _get_or_create(
        "claim_decomposer:en_core_web_sm",
        ClaimDecomposer,
    )


def runtime_cache_status(device: str) -> dict[str, bool]:
    """Report which expensive model objects are already cached."""
    from src.retrieval.scoped_search import DEFAULT_MODEL

    normalized_device = device.lower()
    keys = {
        "embedding_model": f"embedding:{DEFAULT_MODEL}",
        "cross_encoder": f"cross_encoder:{normalized_device}",
        "nli_verifier": f"nli:{normalized_device}",
        "claim_decomposer": "claim_decomposer:en_core_web_sm",
    }
    with _LOCK:
        return {name: key in _CACHE for name, key in keys.items()}
