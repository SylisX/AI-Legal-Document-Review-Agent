# AI-Powered Legal Document Review Agent with Hybrid Retrieval and Citation Verification

## Project Overview

This project develops an evidence-grounded AI-powered legal document review system for analyzing selected legal contracts.

The system focuses on:

- Hybrid sparse and dense retrieval
- BM25 lexical retrieval
- Dense semantic retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Legal NLP
- LLM-based document review
- Atomic claim decomposition
- Citation extraction
- Citation verification
- NLI-based support classification
- Explainable risk assessment
- Human-in-the-loop legal review

## Document Scope

The initial document scope includes:

- Non-Disclosure Agreements (NDAs)
- Master Service Agreements (MSAs)
- Leases

## Core Pipeline

Legal Document
→ Ingestion
→ Structure-Aware Parsing
→ Hybrid Retrieval
→ Cross-Encoder Reranking
→ LLM Review
→ Claim Decomposition
→ Citation Mapping
→ Citation Verification
→ Risk Assessment
→ Human Review

## Research Focus

The research investigates whether hybrid retrieval combined with citation verification can improve factual reliability and reduce unsupported claims in AI-powered legal document review.

## Project Boundaries

The system is intended as an evidence-grounded legal document review and decision-support tool.

It is not intended to:

- Replace qualified legal professionals
- Provide legally binding advice
- Make final legal decisions
- Guarantee legal enforceability
- Autonomously negotiate or execute contracts
- Perform automated legally binding drafting without human attorney review and approval

## Project Status

Phase 0 — Complete

Phase 1 — Environment, Repository & Architecture Setup

Current Task:

Phase 1, Task 1 — Initialize Git Repository and Secure `.gitignore`