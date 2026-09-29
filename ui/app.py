from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import fitz
import numpy as np
import streamlit as st
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI-Powered Legal Document Review System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CONFIGURATION
# ============================================================

DENSE_MODEL_NAME = "BAAI/bge-base-en-v1.5"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 60.0
BM25_WEIGHT = 1.0
DENSE_WEIGHT = 1.0

BM25_CANDIDATES = 50
DENSE_CANDIDATES = 50
HYBRID_CANDIDATES = 30
FINAL_EVIDENCE = 5


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0b0f14;
        color: #e6edf3;
    }

    [data-testid="stSidebar"] {
        background-color: #11161d;
        border-right: 1px solid #26303b;
    }

    .main-title {
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .subtitle {
        color: #8b949e;
        font-size: 16px;
        margin-bottom: 28px;
    }

    .metric-card {
        background: #11161d;
        border: 1px solid #26303b;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
    }

    .metric-number {
        font-size: 27px;
        font-weight: 700;
    }

    .metric-label {
        color: #8b949e;
        font-size: 13px;
        margin-top: 4px;
    }

    .evidence-card {
        background: #11161d;
        border: 1px solid #303b48;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 14px;
    }

    .evidence-title {
        font-size: 17px;
        font-weight: 650;
        margin-bottom: 8px;
    }

    .evidence-meta {
        color: #8b949e;
        font-size: 13px;
        margin-bottom: 10px;
    }

    .evidence-text {
        color: #d8dee4;
        line-height: 1.65;
        font-size: 14px;
    }

    .status-ok {
        color: #3fb950;
        font-weight: 600;
    }

    .status-info {
        color: #58a6ff;
        font-weight: 600;
    }

    .status-pending {
        color: #d29922;
        font-weight: 600;
    }

    .pipeline-box {
        background: #11161d;
        border: 1px solid #26303b;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 15px;
    }

    .method-badge {
        display: inline-block;
        background: #1f2937;
        border: 1px solid #374151;
        border-radius: 6px;
        padding: 4px 8px;
        margin-right: 5px;
        font-size: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA STRUCTURE
# ============================================================

@dataclass
class DocumentChunk:
    chunk_id: str
    page_number: int
    chunk_number: int
    text: str


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "document_name": None,
    "document_hash": None,
    "pages": 0,
    "chunks": [],
    "bm25": None,
    "dense_model": None,
    "dense_embeddings": None,
    "cross_encoder": None,
    "analysis_complete": False,
    "last_question": None,
    "last_results": [],
}


for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# TEXT PROCESSING
# ============================================================

def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """
    Legal-document BM25 tokenizer.

    Kept deliberately conservative so legal terminology,
    numbers and hyphenated concepts are not aggressively removed.
    """

    return re.findall(
        r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*",
        text.lower(),
    )


# ============================================================
# CHUNKING
# ============================================================

def split_text_into_chunks(
    text: str,
    page_number: int,
    document_hash: str,
    max_words: int = 180,
    overlap: int = 40,
) -> list[DocumentChunk]:

    words = text.split()

    if not words:
        return []

    chunks = []

    start = 0
    chunk_number = 0

    while start < len(words):

        end = min(
            start + max_words,
            len(words),
        )

        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words).strip()

        if chunk_text:

            raw_id = (
                f"{document_hash}:"
                f"page:{page_number}:"
                f"chunk:{chunk_number}"
            )

            chunk_id = hashlib.sha256(
                raw_id.encode("utf-8")
            ).hexdigest()[:16]

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    page_number=page_number,
                    chunk_number=chunk_number,
                    text=chunk_text,
                )
            )

        if end >= len(words):
            break

        start = max(
            end - overlap,
            start + 1,
        )

        chunk_number += 1

    return chunks


# ============================================================
# PDF ANALYSIS
# ============================================================

def analyze_pdf(uploaded_file):
    pdf_bytes = uploaded_file.getvalue()

    document_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf",
    )

    all_chunks: list[DocumentChunk] = []

    page_count = len(document)

    for page_index in range(page_count):

        page = document[page_index]

        raw_text = page.get_text("text")
        text = normalize_text(raw_text)

        page_chunks = split_text_into_chunks(
            text=text,
            page_number=page_index + 1,
            document_hash=document_hash,
        )

        all_chunks.extend(page_chunks)

    document.close()

    return (
        all_chunks,
        page_count,
        document_hash,
    )


# ============================================================
# BM25
# ============================================================

def build_bm25(
    chunks: list[DocumentChunk],
):

    tokenized_chunks = [
        tokenize(chunk.text)
        for chunk in chunks
    ]

    valid_pairs = [
        (chunk, tokens)
        for chunk, tokens
        in zip(chunks, tokenized_chunks)
        if tokens
    ]

    if not valid_pairs:
        raise RuntimeError(
            "No searchable text was produced for BM25."
        )

    valid_chunks = [
        item[0]
        for item in valid_pairs
    ]

    valid_tokens = [
        item[1]
        for item in valid_pairs
    ]

    bm25 = BM25Okapi(
        valid_tokens
    )

    return bm25, valid_chunks


# ============================================================
# DENSE MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def load_dense_model():

    return SentenceTransformer(
        DENSE_MODEL_NAME
    )


# ============================================================
# CROSS ENCODER
# ============================================================

@st.cache_resource(show_spinner=False)
def load_cross_encoder():

    return CrossEncoder(
        CROSS_ENCODER_MODEL_NAME,
        max_length=512,
    )


# ============================================================
# DENSE INDEX
# ============================================================

def build_dense_embeddings(
    chunks: list[DocumentChunk],
):

    model = load_dense_model()

    texts = [
        chunk.text
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    return model, embeddings


# ============================================================
# BM25 RETRIEVAL
# ============================================================

def retrieve_bm25(
    bm25,
    chunks: list[DocumentChunk],
    query: str,
    top_k: int,
):

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(
        query_tokens
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )

    results = []

    for rank, index in enumerate(
        ranked_indices[:top_k],
        start=1,
    ):

        chunk = chunks[index]

        results.append(
            {
                "chunk_id": chunk.chunk_id,
                "rank": rank,
                "score": float(scores[index]),
                "chunk": chunk,
            }
        )

    return results


# ============================================================
# DENSE RETRIEVAL
# ============================================================

def retrieve_dense(
    model,
    embeddings,
    chunks,
    query: str,
    top_k: int,
):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32,
    )[0]

    scores = embeddings @ query_embedding

    ranked_indices = np.argsort(
        -scores
    )

    results = []

    for rank, index in enumerate(
        ranked_indices[:top_k],
        start=1,
    ):

        index = int(index)
        chunk = chunks[index]

        results.append(
            {
                "chunk_id": chunk.chunk_id,
                "rank": rank,
                "score": float(scores[index]),
                "chunk": chunk,
            }
        )

    return results


# ============================================================
# RRF
# ============================================================

def rrf_fuse(
    bm25_results,
    dense_results,
    top_k: int,
):

    """
    Same validated Phase 6 RRF formulation:

        BM25 contribution = 1 / (60 + rank)
        Dense contribution = 1 / (60 + rank)

    Equal weights are used for the prototype.
    """

    scores = {}
    metadata = {}

    for item in bm25_results:

        chunk_id = item["chunk_id"]

        scores.setdefault(
            chunk_id,
            0.0,
        )

        scores[chunk_id] += (
            BM25_WEIGHT
            / (RRF_K + item["rank"])
        )

        metadata.setdefault(
            chunk_id,
            item,
        )

    for item in dense_results:

        chunk_id = item["chunk_id"]

        scores.setdefault(
            chunk_id,
            0.0,
        )

        scores[chunk_id] += (
            DENSE_WEIGHT
            / (RRF_K + item["rank"])
        )

        metadata.setdefault(
            chunk_id,
            item,
        )

    ranked = sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            item[0],
        ),
    )

    results = []

    for rank, (
        chunk_id,
        rrf_score,
    ) in enumerate(
        ranked[:top_k],
        start=1,
    ):

        item = metadata[chunk_id]

        results.append(
            {
                "chunk_id": chunk_id,
                "rank": rank,
                "rrf_score": float(
                    rrf_score
                ),
                "chunk": item["chunk"],
            }
        )

    return results


# ============================================================
# CROSS-ENCODER RERANKING
# ============================================================

def rerank_with_cross_encoder(
    query: str,
    hybrid_results,
    top_k: int = FINAL_EVIDENCE,
):

    if not hybrid_results:
        return []

    model = load_cross_encoder()

    pairs = [
        (
            query,
            item["chunk"].text,
        )
        for item in hybrid_results
    ]

    scores = model.predict(
        pairs,
        show_progress_bar=False,
    )

    scored = []

    for item, score in zip(
        hybrid_results,
        scores,
    ):

        scored.append(
            {
                **item,
                "cross_encoder_score": float(
                    score
                ),
            }
        )

    scored.sort(
        key=lambda item: (
            -item["cross_encoder_score"],
            item["chunk_id"],
        )
    )

    return scored[:top_k]


# ============================================================
# COMPLETE RETRIEVAL PIPELINE
# ============================================================

def search_document(
    question: str,
    use_cross_encoder: bool = True,
):

    chunks = st.session_state.chunks
    bm25 = st.session_state.bm25
    dense_model = st.session_state.dense_model
    dense_embeddings = (
        st.session_state.dense_embeddings
    )

    if not chunks:
        return []

    # --------------------------------------------------------
    # BM25
    # --------------------------------------------------------

    bm25_results = retrieve_bm25(
        bm25=bm25,
        chunks=chunks,
        query=question,
        top_k=min(
            BM25_CANDIDATES,
            len(chunks),
        ),
    )

    # --------------------------------------------------------
    # Dense
    # --------------------------------------------------------

    dense_results = retrieve_dense(
        model=dense_model,
        embeddings=dense_embeddings,
        chunks=chunks,
        query=question,
        top_k=min(
            DENSE_CANDIDATES,
            len(chunks),
        ),
    )

    # --------------------------------------------------------
    # Hybrid RRF
    # --------------------------------------------------------

    hybrid_results = rrf_fuse(
        bm25_results=bm25_results,
        dense_results=dense_results,
        top_k=min(
            HYBRID_CANDIDATES,
            len(chunks),
        ),
    )

    # --------------------------------------------------------
    # Cross-encoder
    # --------------------------------------------------------

    if use_cross_encoder:

        final_results = (
            rerank_with_cross_encoder(
                query=question,
                hybrid_results=hybrid_results,
                top_k=min(
                    FINAL_EVIDENCE,
                    len(hybrid_results),
                ),
            )
        )

    else:

        final_results = [
            {
                **item,
                "cross_encoder_score": None,
            }
            for item
            in hybrid_results[
                :FINAL_EVIDENCE
            ]
        ]

    return final_results


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "## ⚖️ AI-Powered Legal Document Review System"
    )

    st.caption(
        "AI-powered assistance for legal document analysis"
    )

    st.divider()

    st.markdown(
        "### Prototype Pipeline"
    )

    st.markdown(
        """
        <div class="status-ok">✓ PDF ingestion</div>
        <div class="status-ok">✓ Text extraction</div>
        <div class="status-ok">✓ Chunking</div>
        <div class="status-ok">✓ BM25 retrieval</div>
        <div class="status-ok">✓ Dense retrieval</div>
        <div class="status-ok">✓ Hybrid RRF</div>
        <div class="status-ok">✓ Cross-encoder reranking</div>
        <div class="status-info">○ Citation verification</div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    use_cross_encoder = st.checkbox(
        "Use cross-encoder reranking",
        value=True,
        help=(
            "Uses the completed Phase 7 reranking "
            "implementation for prototype integration. "
            "Full CPU/GPU performance profiling remains "
            "a separate research task."
        ),
    )

    st.caption(
        "RRF: k=60 | BM25 weight: 1.0 | Dense weight: 1.0"
    )

    st.divider()

    st.caption(
        "Current interface is a working prototype."
    )

    st.caption(
        "Citation verification and downstream legal analysis "
        "will be integrated in later stages."
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    'AI-Powered Legal Document Review System'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
    Upload, analyze, and retrieve evidence from your legal documents.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DOCUMENT UPLOAD
# ============================================================

st.subheader(
    "1. Upload Legal Document"
)

uploaded_file = st.file_uploader(
    "Upload a PDF contract or legal document",
    type=["pdf"],
    help="Upload a legal PDF to analyze.",
)


if uploaded_file is not None:

    document_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    if (
        st.session_state.document_hash
        != document_hash
    ):

        with st.spinner(
            "Building document retrieval pipeline..."
        ):

            chunks, page_count, doc_hash = (
                analyze_pdf(
                    uploaded_file
                )
            )

            if not chunks:

                st.error(
                    "No readable text was extracted from this PDF."
                )

                st.stop()

            # ------------------------------------------------
            # BM25
            # ------------------------------------------------

            bm25, searchable_chunks = (
                build_bm25(chunks)
            )

            # ------------------------------------------------
            # Dense
            # ------------------------------------------------

            dense_model, dense_embeddings = (
                build_dense_embeddings(
                    searchable_chunks
                )
            )

            # ------------------------------------------------
            # Save session state
            # ------------------------------------------------

            st.session_state.document_name = (
                uploaded_file.name
            )

            st.session_state.document_hash = (
                doc_hash
            )

            st.session_state.pages = (
                page_count
            )

            st.session_state.chunks = (
                searchable_chunks
            )

            st.session_state.bm25 = (
                bm25
            )

            st.session_state.dense_model = (
                dense_model
            )

            st.session_state.dense_embeddings = (
                dense_embeddings
            )

            st.session_state.analysis_complete = (
                True
            )

            st.session_state.last_question = (
                None
            )

            st.session_state.last_results = (
                []
            )

        st.success(
            "Document retrieval pipeline is ready."
        )


# ============================================================
# DOCUMENT INFORMATION
# ============================================================

if st.session_state.analysis_complete:

    st.divider()

    st.subheader(
        "2. Document Analysis"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-number">
                    {st.session_state.pages}
                </div>
                <div class="metric-label">
                    Pages
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-number">
                    {len(st.session_state.chunks)}
                </div>
                <div class="metric-label">
                    Searchable Chunks
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:

        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-number">
                    ✓
                </div>
                <div class="metric-label">
                    Dense Index
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:

        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-number">
                    ✓
                </div>
                <div class="metric-label">
                    Hybrid RRF
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"**Document:** `{st.session_state.document_name}`"
    )

# ============================================================
# QUESTION SECTION
# ============================================================

if st.session_state.analysis_complete:

    st.divider()

    st.subheader(
        "3. Ask a Question"
    )

    question = st.text_area(
        "What would you like to review?",
        placeholder=(
            "Example: What are the termination "
            "provisions in this agreement?"
        ),
        height=110,
    )

    col1, col2 = st.columns(
        [1, 5]
    )

    with col1:

        search_clicked = st.button(
            "🔍 Analyze",
            type="primary",
            use_container_width=True,
        )

    if search_clicked:

        if not question.strip():

            st.warning(
                "Please enter a legal question."
            )

        else:

            with st.spinner(
                "Running BM25 + dense + RRF + reranking..."
            ):

                results = search_document(
                    question=question,
                    use_cross_encoder=(
                        use_cross_encoder
                    ),
                )

            st.session_state.last_question = (
                question
            )

            st.session_state.last_results = (
                results
            )


# ============================================================
# EVIDENCE RESULTS
# ============================================================

if (
    st.session_state.analysis_complete
    and st.session_state.last_results
):

    st.divider()

    st.subheader(
        "4. Evidence Candidates"
    )

    st.caption(
        "Evidence retrieved from the uploaded document. "
        "The system does not generate a legal conclusion."
    )

    for rank, result in enumerate(
        st.session_state.last_results,
        start=1,
    ):
        chunk = result["chunk"]

        rrf_score = result.get("rrf_score", 0.0)
        cross_score = result.get("cross_encoder_score")

        st.markdown(f"### #{rank} — Page {chunk.page_number}")

        st.caption(
            f"Chunk ID: {chunk.chunk_id} | "
            f"RRF Score: {rrf_score:.6f}"
        )

        if cross_score is not None:
            st.caption(
                f"Cross-Encoder Score: {cross_score:.4f}"
            )

        st.write(chunk.text)

        st.divider()


# ============================================================
# EMPTY STATE
# ============================================================

elif not st.session_state.analysis_complete:

    st.info(
        "Upload a legal PDF to begin document analysis."
    )

    st.markdown(
        """
        ### Prototype workflow

        **Upload PDF → Analyze → Ask Question → Retrieve Evidence**

        The prototype currently performs document-specific
        lexical retrieval, dense semantic retrieval, Hybrid RRF
        fusion, and optional cross-encoder reranking.

        Citation verification and downstream legal analysis
        are intentionally not connected yet.
        """
    )