# EGLR-HV — Evidence-Grounded Legal Review

EGLR-HV (Evidence-Grounded Legal Review with Hybrid Retrieval and Verification) is a local research prototype for reviewing commercial contract PDFs. It retrieves passages from an uploaded contract, generates a structured answer tied to those passages, and provides citation, provenance, and automated claim-support signals for human review.

This repository contains the research pipeline, benchmark and evaluation tooling, saved outputs, a FastAPI backend, and a browser interface. It is intended for research and supervised demonstrations. It is not legal advice and does not replace a qualified lawyer.

## Contents

- [Research purpose and boundaries](#research-purpose-and-boundaries)
- [Capabilities](#capabilities)
- [Review workflow and data handling](#review-workflow-and-data-handling)
- [Architecture and source map](#architecture-and-source-map)
- [Local installation and configuration](#local-installation-and-configuration)
- [API routes](#api-routes)
- [Development history and research artifacts](#development-history-and-research-artifacts)
- [Evaluation findings and limitations](#evaluation-findings-and-limitations)
- [External NLI evaluation on ContractNLI](#external-nli-evaluation-on-contractnli)
- [Output inventory](#output-inventory)
- [Tests and reproducibility](#tests-and-reproducibility)
- [Privacy and responsible use](#privacy-and-responsible-use)
- [Licensing and attribution](#licensing-and-attribution)

## Research purpose and boundaries

The project investigates whether hybrid lexical and semantic retrieval, reranking, and evidence-linked verification can improve legal-document review reliability and explainability. CUAD contracts are used for research evaluation. Evidence is represented as source passages tied to document, chunk ID, and location.

Groundedness labels are Supported, Partially Supported, Unsupported, and Unverifiable. NLI scores are automated model outputs, not calibrated legal confidence or proof of legal correctness. Risk scores are uncalibrated review-priority heuristics, not probabilities of legal harm. A reviewer must inspect cited sources and make the legal judgment.

## Capabilities

- PDF extraction and structure-aware parsing; sentence-aware chunking with deterministic IDs and source metadata.
- BM25 lexical retrieval, dense semantic retrieval, Reciprocal Rank Fusion (RRF), and cross-encoder reranking.
- Evidence-constrained LLM generation of structured reviews with atomic claims and citations.
- Citation ID, source quote/span, and provenance validation.
- Claim decomposition, NLI support checks, groundedness labels, and evidence-linked risk findings.
- Local FastAPI API and browser UI for upload, contract review, verification, citation navigation, exports, and temporary-session deletion.
- Optional Global Corpus comparison with separately cited examples from the frozen CUAD held-out test corpus. These examples do not provide evidence about the uploaded contract and never feed `/review` or `/verify`.
- Local research scripts for benchmark generation, retrieval evaluation, baselines, ablations, failure analysis, statistical analysis, and figures.

## Review workflow and data handling

### Uploaded contract review

1. Upload a PDF to create an in-memory temporary session. The API checks the PDF signature and extension and enforces a 25 MB limit.
2. PDF parsing, chunking, embedding, and retriever construction begin on the first review question, not at upload.
3. BM25 and dense retrieval search only the uploaded document. RRF fuses candidates; a cross-encoder reranks them.
4. The API defaults to five evidence passages (range one to ten) and fits evidence to the prompt budget without truncating source text.
5. The configured LLM returns a structured evidence-constrained review. The pipeline validates evidence IDs, decomposes claims, checks provenance/spans, and runs NLI support checks against cited text.
6. Follow-up questions reuse that session’s prepared contract representation. Embedding, cross-encoder, NLI, and claim-decomposition model instances are cached in the running process.
7. Sessions expire after 30 minutes of inactivity, are removed through the delete endpoint, or disappear on server process exit.

Uploaded PDF bytes and prepared state are kept in memory for the live session. A temporary filesystem copy is used during preparation and removed when its temporary directory closes. Provider requests may include retrieved contract excerpts; do not upload confidential documents unless your provider and data-handling arrangements authorize it.

### Global Corpus reference mode

The UI’s “Compare with global corpus” scope searches the frozen CUAD held-out test corpus using lexical and dense retrieval, fuses rankings, and returns ranked examples with source contract and paragraph references. A constrained LLM synthesis may compare features visible in those passages.

This curated benchmark subset is not a representative market survey. Results must not be presented as typical market terms, adequacy advice, or legal conclusions. Global results are separate from uploaded-contract claims, risk findings, citations, and verification.

### Exports and diagnostics

Chat and contract summaries can be exported as Markdown (.md), PDF through the browser print/save dialog, or editable Word (.docx). The Diagnostics benchmark controls are a UI preview; they do not execute the full research benchmark. Benchmark runs are local evaluation workflows.

## Architecture and source map

| Location | Responsibility |
| --- | --- |
| `api/main.py` | FastAPI app, Pydantic validation, sessions, API routes, and UI serving |
| `ui/index.html` | Browser interface structure, search scopes, upload, diagnostics notice, and export dialog |
| `ui/app.js` | API requests, scope separation, claims, risks, citations, sessions, and exports |
| `ui/style.css` | Browser interface styling |
| `ui/app.py` | Retained Streamlit interface entry point |
| `src/ingestion/` | PDF extraction |
| `src/parsing/` | Structure recognition, chunking, IDs, metadata, CUAD schema/splits, provenance, and adversarial cases |
| `src/retrieval/` | Legal tokenizer, BM25, dense/scoped retrieval, RRF, candidate pools, evaluators, and Global Corpus |
| `src/reranking/` | Cross-encoder, reranking, latency, and ranking metrics |
| `src/generation/` | Provider-neutral LLM client, constrained prompts, review schemas, and telemetry |
| `src/decomposition/` | Atomic claim decomposition and citation extraction/mapping |
| `src/verification/` | NLI, support labels, metrics, baselines, benchmarks, ablations, and statistics |
| `src/risk/` | Explainable findings, source provenance, scoring, and human-review recommendations |
| `src/pipeline/` | Document preparation, end-to-end controller, modes, errors, and model cache |
| `src/analysis/` | Failure analysis, significance tests, and figures |
| `tests/` | Focused verification scripts |
| `scripts/` | Chunk, parser, benchmark-integrity, controlled-ablation reporting, ONNX, and ContractNLI evaluation utilities |
| `configs/` | Configuration |
| `data/` | CUAD source data and sample contract |
| `outputs/` | Derived data, indexes/embeddings, generated answers, metrics, failures, and figures |
| `indexes/`, `models/` | Retrieval indexes and classifier artifacts |
| `logs/` | Application logs |
| `docs/development_logs/` | Development records and summaries |
| `docs/Fortnight/` | Fortnight reports |
| `requirements.txt` | Pinned Python dependencies |
| `.env.example` | Environment-variable template |
| `.gitignore` | Secret and generated-file exclusion rules |

### Models and providers

- Embeddings: BAAI/bge-base-en-v1.5; all-mpnet-base-v2 was also checked during selection.
- Cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2.
- NLI: FacebookAI/roberta-large-mnli.
- Claim parser: spaCy en_core_web_sm.
- Clause classification experiments: TF-IDF/Logistic Regression and LegalBERT with ONNX CPU inference.
- LLM generation: configured OpenAI, Groq, or Gemini client. Provider/model and credentials come from environment settings. The local transformer models perform retrieval, reranking, parsing, or verification; they do not replace the external generation provider.

## Local installation and configuration

Use Python 3.12 (the development environment), Git, and enough disk/memory for PyTorch, transformer models, embeddings, indexes, and benchmark artifacts. Initial model downloads and live generation may require internet.

Windows PowerShell, from the project root:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

If activation is blocked:

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Copy `.env.example` to `.env` and set the provider, model, and matching key. Never commit `.env`.

~~~dotenv
LLM_PROVIDER=gemini
LLM_MODEL=your-configured-model
GEMINI_API_KEY=your-key
~~~

For OpenAI, set `OPENAI_API_KEY`; for Groq, set `GROQ_API_KEY`. Set `LLM_PROVIDER` and `LLM_MODEL` to match the chosen provider. A provider key is required for generation even if the API server itself starts.

Start the local service:

~~~powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
~~~

Open:

- UI: http://127.0.0.1:8000/
- Health check: http://127.0.0.1:8000/health
- API docs: http://127.0.0.1:8000/docs

If port 8000 is already occupied, another process may still serve a page even when the current Uvicorn command failed. Check the listener/PID or choose another port.

### API routes

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Health status |
| `POST` | `/upload` | Create a temporary session from a PDF |
| `GET` | `/session/{session_id}/document.pdf` | Stream the active session PDF |
| `POST` | `/review` | Review using only uploaded-contract evidence |
| `POST` | `/verify` | Automated NLI comparison for session claims and evidence |
| `POST` | `/compare/global` | Search and summarize separately cited corpus examples |
| `DELETE` | `/session/{session_id}` | Delete a temporary session |

Use `/docs` for exact schemas. The upload endpoint accepts PDF only; DOCX parsing is not implemented.

## Development history and research artifacts

This history is organized by named work areas rather than numbered task lists. Development records are under docs/development_logs/.

### Research scope and environment

Defined evidence-grounded review of commercial agreements, CUAD evaluation, groundedness labels, and the decision-support boundary. Environment setup includes Git/secret handling, pinned dependencies, structured JSON logging, and later GPU use for LegalBERT training. Separate development logs for initial scope/environment work were not present in the reviewed log set; those descriptions are reconstructed from project records, code, and outputs.

### PDF ingestion and structural parsing

`src/ingestion/pdf_ingestion.py` extracts PDF content. `src/parsing/clause_parser.py` detects headings and clauses; it was refined after uppercase legal statements were misclassified as headings. `src/parsing/chunking.py` creates sentence-aware chunks. The recorded sample produced 81 structural elements and 42 chunks, with a maximum of 256 tokens and at least 40 tokens of overlap. `src/parsing/chunk_ids.py` assigns deterministic UUIDv5 IDs; metadata and provenance modules preserve page and source information.

Recorded parsing outputs:

- `outputs/ingestion_result.json`
- `outputs/parsed_structure.json`
- `outputs/chunks.json`
- `outputs/chunks_with_ids.json`
- `outputs/chunks_with_metadata.json`

### CUAD preparation and provenance

`src/parsing/cuad_parser.py`, `benchmark_schema.py`, `benchmark_split.py`, and `adversarial_cases.py` create the benchmark data. Recorded artifacts describe 510 contracts, 41 clause categories, 20,910 question/clause records, 13,823 answer/citation records, and 769 held-out adversarial cases. The frozen test evaluation uses 924 questions from 77 contracts.

Recorded benchmark outputs:

- `outputs/cuad_parsed.json`
- `outputs/benchmark_schema.json`
- `outputs/benchmark_splits.json`
- `outputs/benchmark_provenance.json`
- `outputs/adversarial_cases.json`

The project summary notes that a standalone dataset-schema development log was not present in the reviewed records.

### BM25, dense retrieval, hybrid fusion, and reranking

`src/retrieval/legal_tokenizer.py` and `bm25_retriever.py` implement legal-aware BM25; `bm25_failure_analysis.py` analyzes terminology misses. Related outputs are listed in the [BM25 retrieval inventory](#bm25-retrieval).

`src/retrieval/dense_retriever.py` and `dense_benchmark_index.py` build normalized embeddings and FAISS indexes. `src/retrieval/rrf_fusion.py` and `hybrid_candidate_pool.py` combine BM25 and dense rankings; `freeze_hybrid_pool.py` freezes the pool. `src/reranking/` implements the cross-encoder and associated metrics/latency work. Results show trade-offs, not consistent gains over BM25. See the [dense, hybrid, and reranking inventory](#dense-retrieval-hybrid-fusion-and-reranking).

### Clause-classification experiments

`src/classification/` trains and evaluates TF-IDF/Logistic Regression and LegalBERT. Recorded held-out LegalBERT precision was 0.325023, recall 0.467558, and Macro-F1 0.316832 over 41 categories. It was exported to ONNX for CPU inference; one logged real clause did not rank the gold class first. It is experimental and not a legal decision-maker. See `outputs/phase8_task1_tfidf_logreg_metrics.json` and the model folders listed under [Input data and model artifacts](#input-data-and-model-artifacts).

### Constrained generation, claims, citations, NLI, and explainability

src/generation/llm_client.py handles provider calls; prompts.py defines evidence constraints; schemas.py validates structured output; telemetry.py records token/latency data. src/decomposition/ implements atomic claim and citation handling. src/verification/nli_verifier.py and groundedness_classifier.py assess cited evidence against claims. src/risk/ links explanations and heuristic findings to source passages, spans, and human-review recommendations. The prompt forbids invented evidence IDs and unsupported factual claims. NLI remains a screening signal, not legal correctness.

### End-to-end pipeline and research evaluation

src/pipeline/master_controller.py integrates document preparation, scoped hybrid retrieval, reranking, generation, claim/citation processing, provenance, and verification. error_handling.py handles empty retrieval and prompt/evidence limits; runtime_cache.py reuses local models. src/verification/benchmark.py, baseline.py, dense_rag.py, and bm25_baseline.py manage evaluation conditions.

Saved evaluations compare zero-shot, Dense RAG, BM25 RAG, and EGLR-HV on the frozen 924 questions. Zero-shot has no structured citations or claims, so citation- and claim-level measures do not apply to that condition.

Key generation and baseline evaluation outputs:

- `outputs/phase11_task3_metrics.json`
- `outputs/phase11_task4_gemini_global_matched20_results.json`
- `outputs/phase11_task4_gemini_scoped_full_results.json`
- `outputs/phase11_task4_gemini_scoped_smoke_results.json`
- `outputs/phase11_task4_gemini_smoke_results.json`
- `outputs/phase11_task4_pilot_results.json`
- `outputs/phase11_task4_scoped_pilot_results.json`
- `outputs/phase11_task4_smoke_results.json`
- `outputs/phase14_task1_retrieval_metrics.csv`
- `outputs/phase14_task2_zero_shot_baseline.json` and `.csv`
- `outputs/phase14_task3_dense_rag_baseline.json` and `.csv`
- `outputs/phase14_task4_bm25_baseline.json` and `.csv`
- `outputs/phase14_task5_automated_evaluation.json` and `.csv`
- `outputs/phase14_task5_checkpoint.jsonl`

Ablations in `src/verification/ablation_*.py` and `ablation_matrix.py` compare retrieval, reranking, and verification. Retrieval and reranking compare evidence-ranking metrics on the same 924 scoped questions. The verification ablation reuses frozen EGLR-HV answers: OFF omits NLI labels and ON attaches them. It does not change the generated answer, test an answer-revision/abstention policy, or establish NLI accuracy.

The saved BM25 RAG and EGLR-HV generation conditions use Gemini `gemini-3.1-flash-lite`, temperature 0, the same 924 questions, the same evidence-constrained prompt/output schema, and up to five evidence passages. Their retrieved/ranked passages differ, so passage text length and total prompt-token counts are not identical. Dense RAG uses the same generator settings, question set, and five-passage maximum. Zero-shot uses a distinct no-evidence prompt and is not prompt-matched to the RAG conditions. In raw Phase 11 results, `vanilla_rag` is the BM25 RAG condition; Phase 14 labels it `bm25_rag`.

Run `python scripts/report_controlled_ablations.py` to validate saved question-set and generation metadata alignment and generate `outputs/controlled_ablation_report.md`. This reads saved files only: it does not call an LLM or rerun evaluation. Its NLI-derived unsupported rate is an automated screening metric, not human-verified correctness.

The saved report confirms 924 matched, unique question IDs across the compared generation conditions. BM25 RAG and EGLR-HV used the same evidence-constrained prompt/output schema, Gemini `gemini-3.1-flash-lite`, temperature 0, and a maximum of five passages; their retrieved/ranked passage content differed. Dense RAG used the same generator settings and five-passage maximum. Zero-shot used a no-evidence prompt and is contextual rather than prompt-matched. The results below reproduce the saved report:

| Condition | Citation precision | Citation recall | Automated unsupported rate | Prompt tokens |
| --- | ---: | ---: | ---: | ---: |
| Zero-shot | N/A | N/A | N/A | 102,952 |
| Dense RAG | 0.2519 | 0.4562 | 0.2333 | 2,614,296 |
| BM25 RAG | 0.3183 | 0.5281 | 0.1992 | 2,633,341 |
| EGLR-HV | 0.2766 | 0.5009 | 0.2135 | 2,624,234 |

The retrieval ablation recorded Recall@5 / Recall@10 / gold-span Recall@10 / MRR of 0.5376 / 0.6715 / 0.7268 / 0.4889 for BM25, 0.4423 / 0.6117 / 0.6742 / 0.4151 for Dense, and 0.5107 / 0.6615 / 0.7071 / 0.4850 for Hybrid RRF. Adding the cross-encoder to Hybrid RRF changed those metrics by -0.0001 / +0.0142 / +0.0128 / -0.0183, respectively. Thus it improved the two broader-recall measures while slightly reducing Recall@5 and MRR in this run.

The verification ablation attaches 2,654 labels to the same frozen EGLR-HV claims: 1,568 Supported, 34 Partially Supported, 435 Unsupported, and 617 Unverifiable. Verification ON adds labels; it does not revise the answer. These results do not show that verification improves answer correctness. All unsupported-rate values are automated NLI-derived measures, not human-verified legal-error rates.

Key ablation and statistical outputs:

- `outputs/phase15_task1_retrieval_ablation.csv`
- `outputs/phase15_task2_reranking_ablation.csv`
- `outputs/phase15_task3_verification_ablation.csv`
- `outputs/phase15_task4_ablation_matrix.csv`
- `outputs/phase15_statistical_analysis.csv` and `.json`

### Failure analysis and research figures

`src/verification/error_taxonomy.py` and `src/analysis/` classify failures and create representative examples and frequency summaries. Counts over 924 questions: 26 retrieval misses (2.81%), 339 reranker suppressions (36.69%), 151 NLI-screened generation candidates (16.34%), and 408 with no automatic error signal (44.16%). The screened 151 are not confirmed errors, and no signal does not imply correctness. Verifier error was not measured without independent human labels.

Key failure-analysis outputs:

- `outputs/phase16_task1_error_classification.csv` and `.json`
- `outputs/phase16_task1_error_taxonomy.json`
- `outputs/phase16_task2_representative_failures.csv` and `.json`
- `outputs/phase16_task3_error_frequency.csv` and `.json`

`src/verification/statistical_analysis.py` and `src/analysis/paired_significance.py` analyze paired contract-level averages over 77 contracts with Holm correction. No comparison met adjusted *p* < 0.01. Figure tools export PDF, EPS, and PNG.

Key statistical and figure outputs:

- `outputs/phase17_task1_significance.csv` and `.json`
- `outputs/phase17_task2_retrieval_comparison.pdf`, `.eps`, and `.png`
- `outputs/phase17_task3_hallucination_rate.pdf`, `.eps`, and `.png`

### Local API, browser UI, session cleanup, and Global Corpus

The local API implementation in `api/main.py` exposes health, upload, document streaming, review, verification, global comparison, and session deletion. Pydantic schemas validate inputs and outputs. Upload is PDF-only and limited to 25 MB. Sessions are in memory and expire after 30 minutes. Parsing and indexing occur on the first question and are reused during the session; temporary preparation files are removed.

`ui/index.html`, `ui/app.js`, and `ui/style.css` implement upload, review perspective, contract-only default search, per-term risk panels, answer citations, a source evidence inspector, PDF page/offset navigation, Global Corpus mode, Markdown/PDF/DOCX exports, and delete-session behavior.

`src/retrieval/global_corpus.py` independently searches the frozen CUAD held-out corpus. `/compare/global` produces separately referenced examples and may generate a constrained summary; results do not alter uploaded-contract evidence or `/verify`. Isolation and focused evidence checks include `tests/verify_global_corpus_separation.py` and `tests/verify_claim_focused_evidence.py`. The browser Diagnostics benchmark button is a non-connected preview; full research benchmarking is performed locally.

Development records include:

- `docs/development_logs/Phase_0-17_Project_Summary.docx`
- `docs/development_logs/Phase_02.docx`
- `docs/development_logs/Phase_04.docx` through `docs/development_logs/Phase_18.docx`
- `docs/development_logs/Scoped vs Global with Scoped Data.docx`
- `docs/Fortnight/Fortnight 1.docx` through `docs/Fortnight/Fortnight 4.docx`

The Phase 0–17 summary explicitly says standalone logs for initial scope, environment, and dataset-schema work were unavailable in the reviewed record set.

## Evaluation findings and limitations

Recorded operational unsupported-claim rates from automated NLI labels:

| Condition | Rate |
|---|---:|
| Dense RAG | 23.33% |
| BM25 RAG | 19.92% |
| EGLR-HV | 21.35% |

EGLR-HV is below Dense RAG and above BM25 RAG on this measure; results are mixed. The paired statistical analysis did not establish superiority at adjusted p < 0.01. These are not human-verified legal hallucination rates. There is no independent verifier-error rate or human-rated correctness study in the reviewed artifacts. Explainability features exist, but their effect has not been measured by human reviewers.

### External NLI evaluation on ContractNLI

scripts/evaluate_contractnli_nli.py evaluates the project’s FacebookAI/roberta-large-mnli checkpoint on the official ContractNLI test split. It reports sentence-evidence pair metrics and an exploratory aggregation to contract-hypothesis cases. The script does not call the generation API or alter the application pipeline.

The protocol uses gold evidence spans for entailment/contradiction examples and deterministically samples non-evidence sentence spans as Neutral examples. It is therefore an oracle-evidence window evaluation: it measures the NLI model on legal text, not retrieval, full-document review, or correctness of EGLR-HV-generated answers. The command below runs a class-balanced pilot (up to 100 windows per class). Omit --max-per-class 100 to score every generated test window; the full CPU run can take substantially longer. The sample count, seed, threshold policy, confusion matrix, and limitations are saved in the report.

Download the official ContractNLI archive (CC BY 4.0) and run the evaluation from the repository root:

~~~powershell
New-Item -ItemType Directory -Force data\benchmark | Out-Null
Invoke-WebRequest -Uri https://raw.githubusercontent.com/stanfordnlp/contract-nli/gh-pages/resources/contract-nli.zip -OutFile data\benchmark\contract-nli.zip
.\.venv\Scripts\python.exe scripts\evaluate_contractnli_nli.py --max-per-class 100
~~~

Pilot result: the 300-window class-balanced sample scored 0.570 accuracy and 0.5609 macro-F1. Class F1 was 0.4681 for Entailment, 0.6322 for Contradiction, and 0.5825 for Neutral. Because the sample deliberately contains 100 windows per class, its accuracy is not an estimate of the natural test-set class distribution. This small pilot is diagnostic only; it does not validate legal correctness or support a claim that abstention/revision improves answers.

### Full saved ContractNLI evaluation

The completed full evidence-window evaluation is recorded in `outputs/contractnli_nli_test_report.json` and the per-window predictions are in `outputs/contractnli_nli_test_predictions.csv`. The run evaluated 12,754 windows: 1,980 Entailment, 424 Contradiction, and 10,350 Neutral. It achieved 0.7613 accuracy and 0.5048 macro-F1. Class results were:

| Class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Entailment | 1,980 | 0.5408 | 0.3515 | 0.4261 |
| Contradiction | 424 | 0.1525 | 0.4623 | 0.2294 |
| Neutral | 10,350 | 0.8659 | 0.8519 | 0.8589 |

An exploratory maximum-window aggregation over 2,091 contract-hypothesis cases scored 0.5696 accuracy and 0.5273 macro-F1. The class distribution is imbalanced toward Neutral, which helps explain why accuracy is higher than macro-F1. Entailment recall and Contradiction precision are limited. This is an oracle-evidence window diagnostic: positive examples use gold evidence, while up to five neutral sentence windows per case are sampled with seed 18. It does not evaluate retrieval, EGLR-HV generated answers, or legal correctness. The results support treating NLI as a screening signal for reviewer attention.

The first run may download the Hugging Face model if it is not cached. Generated files are ignored by Git:

- outputs/contractnli_nli_test_report.json
- outputs/contractnli_nli_test_predictions.csv

Cite Koreeda and Manning, “ContractNLI: A Dataset for Document-level Natural Language Inference for Contracts,” Findings of EMNLP 2021, [ACL Anthology](https://aclanthology.org/2021.findings-emnlp.164/). The dataset is available from the [official repository](https://github.com/stanfordnlp/contract-nli).

## Output inventory

The following are representative artifacts under `outputs/`. This is an inventory of saved results and generated data, not a list of files required to launch the UI. Some large artifacts may be excluded from Git or need to be regenerated; check the associated manifest and provenance files before reproducing a run.

### Parsing and provenance

- `ingestion_result.json`
- `parsed_structure.json`
- `chunks.json`
- `chunks_with_ids.json`
- `chunks_with_metadata.json`
- `cuad_parsed.json`
- `benchmark_schema.json`
- `benchmark_splits.json`
- `benchmark_provenance.json`
- `adversarial_cases.json`

### BM25 retrieval

- `bm25_retrieval_test.json`
- `bm25_benchmark_corpus.json`
- `bm25_baseline_evaluation.json`
- `bm25_baseline_per_query.json`
- `bm25_latency_analysis.json`
- `bm25_terminology_miss_cases.json`
- `bm25_task4_report.json`

### Dense retrieval, hybrid fusion, and reranking

- `dense_baseline_evaluation.json`
- `dense_baseline_per_query.json`
- `dense_benchmark_corpus.json`
- `dense_embeddings_bge_base_en_v1_5.json`
- `dense_embeddings_bge_base_en_v1_5.npz`
- `dense_faiss_bge_base_en_v1_5.index`
- `dense_faiss_bge_base_en_v1_5.json`
- `dense_benchmark_embeddings_bge_base_en_v1_5.npz`
- `dense_benchmark_faiss_bge_base_en_v1_5.index`
- `dense_benchmark_index_manifest.json`
- `frozen_hybrid_candidate_pool.json`
- `hybrid_candidate_pool.json`
- `hybrid_candidate_pool_per_query.json`
- `hybrid_comparative_evaluation.json`
- `hybrid_comparative_per_query.json`
- `phase7_task2_reranked_candidates.json`
- `phase7_task2_reranked_per_query.json`
- `phase7_task4_reranking_metrics.json`

### Generation and baseline evaluation

- `phase11_task3_metrics.json`
- `phase11_task4_gemini_global_matched20_results.json`
- `phase11_task4_gemini_scoped_full_results.json`
- `phase11_task4_gemini_scoped_smoke_results.json`
- `phase11_task4_gemini_smoke_results.json`
- `phase11_task4_pilot_results.json`
- `phase11_task4_scoped_pilot_results.json`
- `phase11_task4_smoke_results.json`
- `phase14_task1_retrieval_metrics.csv`
- `phase14_task2_zero_shot_baseline.csv` and `.json`
- `phase14_task3_dense_rag_baseline.csv` and `.json`
- `phase14_task4_bm25_baseline.csv` and `.json`
- `phase14_task5_automated_evaluation.csv` and `.json`
- `phase14_task5_checkpoint.jsonl`

### Ablations, failures, statistics, and figures

- `phase15_statistical_analysis.csv` and `.json`
- `phase15_task1_retrieval_ablation.csv`
- `phase15_task2_reranking_ablation.csv`
- `phase15_task3_verification_ablation.csv`
- `phase15_task4_ablation_matrix.csv`
- `controlled_ablation_report.md` (generated by the read-only control audit)
- `phase16_task1_error_classification.csv` and `.json`
- `phase16_task1_error_taxonomy.json`
- `phase16_task2_representative_failures.csv` and `.json`
- `phase16_task3_error_frequency.csv` and `.json`
- `phase17_task1_significance.csv` and `.json`
- `phase17_task2_retrieval_comparison.pdf`, `.eps`, and `.png`
- `phase17_task3_hallucination_rate.pdf`, `.eps`, and `.png`
- `phase8_task1_tfidf_logreg_metrics.json`

### Input data and model artifacts

- `data/benchmark/data.zip`
- `data/benchmark/cuad/CUADv1.json`
- `data/benchmark/cuad/test.json`
- `data/benchmark/cuad/train_separate_questions.json`
- `data/raw/CybergyHoldingsInc.pdf`
- `models/phase8_legalbert_onnx/`
- `models/phase8_tfidf_logreg/`

Large datasets, model files, indexes, and generated outputs may be excluded from Git or require separate downloads or generation. Consult the applicable manifests and provenance records before reproducing results.

## Tests and reproducibility

Focused checks are in `tests/` and `scripts/`. Examples:

**Tests**

- `tests/verify_prompt.py`
- `tests/verify_schema.py`
- `tests/verify_claim_decomposition.py`
- `tests/verify_citation_extraction.py`
- `tests/verify_citation_mapping.py`
- `tests/verify_claim_citation_table.py`
- `tests/verify_nli_pipeline.py`
- `tests/verify_groundedness_classifier.py`
- `tests/verify_verification_metrics.py`
- `tests/verify_claim_focused_evidence.py`
- `tests/verify_global_corpus_separation.py`
- `tests/verify_llm_client.py`
- `tests/verify_telemetry.py`

**Utility scripts**

- `scripts/validate_chunk_overlap.py`
- `scripts/check_benchmark_integrity.py`
- `scripts/inspect_blocks.py`
- `scripts/verify_phase8_task4_onnx.py`

~~~powershell
python tests/verify_global_corpus_separation.py
python tests/verify_claim_focused_evidence.py
python scripts/check_benchmark_integrity.py
python scripts/report_controlled_ablations.py
~~~

Research scripts may call an external LLM, consume quota, download models, take time, or overwrite outputs. Inspect script arguments and phase logs first; use validation-only modes, request caps, and checkpoints where provided. The ContractNLI NLI evaluation above uses the local transformer model and does not require an LLM API key. The ContractNLI pilot was run separately; its recorded scope and output are described above.

## Privacy and responsible use

- Keep API keys in `.env` or a secret manager; never hard-code or expose them in browser code or Git.
- The documented API binds to loopback. Do not expose it publicly without authentication, access controls, rate limits, security review, and privacy review.
- Provider calls can contain retrieved contract excerpts. Confirm data-handling permission before using confidential documents.
- Delete sessions when finished. Inactivity expiry and process shutdown also clear in-memory session state.
- Inspect source passages for important findings. Retrieval, generation, citation mapping, and NLI can fail.
- Scores and model signals are not legal advice or calibrated legal-risk measures.

## Licensing and attribution

This README does not grant rights to the code, CUAD, pretrained models, or third-party materials. Follow each license, attribution requirement, and data-use term. See `outputs/benchmark_provenance.json` and upstream documentation. Add a repository license file if the project adopts a license.
