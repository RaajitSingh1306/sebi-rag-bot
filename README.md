# SEBI RAG Bot — Multi-Agent Compliance & Volatility Intelligence

[![Tests](https://img.shields.io/badge/tests-22%2F22%20passed-brightgreen)](#8-results--evaluation)
[![Faithfulness (stale 3,868-chunk index)](https://img.shields.io/badge/faithfulness%20%28n%3D10%2C%203868%20chunks%29-0.738-orange)](#8-results--evaluation)
[![Held-out Recall@5](https://img.shields.io/badge/held--out%20Recall%405-10%2F12-blue)](#8-results--evaluation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Status note:** Hosted live demo links have been removed pending Qdrant Cloud re-ingestion (`ingest_docs.py`) and re-evaluation on the current 4,489-chunk index. The reported `0.738` faithfulness figure was measured on the earlier 3,868-chunk index and is stale.

A portfolio project: a **multi-agent compliance and quantitative market intelligence app** that returns answers together with the retrieved source passages (file and page) for queries on Indian securities, corporate governance, banking risk, and data privacy regulations. Built with **LangGraph**, **Qdrant (cloud or local store)**, **BM25Okapi**, **PyMuPDF**, and **Groq (`openai/gpt-oss-120b`)**, the system pairs dense semantic search with sparse keyword matching, applies a relevance floor that refuses far-off queries (see Limitations), and dynamically queries the [Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform) for live market risk intelligence.

---

## Quick Start & Repo Layout

```bash
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env                    # set GROQ_API_KEY (QDRANT_* optional; defaults to ./qdrant_data)
python scripts/ingest_docs.py           # ingest data/*.pdf into Qdrant collection sebi_rbi_docs
uvicorn backend.main:app --reload       # API on http://localhost:8000 (/docs, /health, /query)
python -m pytest -q                     # 22 offline hermetic tests
python scripts/render_readme.py --check # verify EVAL_RESULTS block matches eval/*.json
```

| Path | Role |
|---|---|
| `backend/` | FastAPI serving layer (`main.py`), LangGraph router/agents (`agents.py`), and hybrid dense+BM25 retriever (`retriever.py`) |
| `scripts/` | PDF ingestion (`ingest_docs.py`), retrieval/LLM-judge evals (`eval_retrieval.py`, `eval_heldout.py`, `eval_rag.py`), README sync (`render_readme.py`), synthetic demo PDF generator (`create_sample_docs.py`) |
| `frontend/` | Next.js 14 + Tailwind dark-mode chat UI |
| `data/` | 5 official Indian regulatory source PDFs (LODR, SAST, ICDR, RBI draft MRM, DPDPA) |
| `eval/` | Saved evaluation reports (`retrieval_report.json`, `heldout*.json`, `ragas_report.json`, `history/`) |
| `tests/` | Offline pytest suite covering retriever, agents, and API |

---

## Table of Contents

- [1. What This Project Does](#1-what-this-project-does)
- [2. Why It Was Built](#2-why-it-was-built)
- [3. System Architecture](#3-system-architecture)
- [4. Tech Stack & Libraries](#4-tech-stack--libraries)
- [5. Data](#5-data)
- [6. Step-by-Step Pipeline](#6-step-by-step-pipeline)
- [7. Problems Faced & How We Solved Them](#7-problems-faced--how-we-solved-them)
- [8. Results & Evaluation](#8-results--evaluation)
- [9. Project Structure](#9-project-structure)
- [10. Getting Started](#10-getting-started)
- [11. API Reference](#11-api-reference)
- [12. Deployment](#12-deployment)
- [13. Connected Portfolio Projects](#13-connected-portfolio-projects)
- [14. Limitations & Known Issues](#14-limitations--known-issues)
- [15. Roadmap / Future Expansion](#15-roadmap--future-expansion)
- [16. License & Disclaimer](#16-license--disclaimer)

---

## 1. What This Project Does

The platform acts as an automated regulatory counsel and quant research companion:

- **Regulatory Q&A over five source documents**: LLM answers generated from retrieved passages of five Indian regulatory texts (four in force, one June 2026 RBI draft):
  - **SEBI LODR (2015)**: Listing Obligations and Disclosure Requirements.
  - **SEBI SAST (2011)**: Substantial Acquisition of Shares and Takeovers.
  - **SEBI ICDR (2018)**: Issue of Capital and Disclosure Requirements (IPOs).
  - **RBI draft guidance on model risk management** (June 2026 draft; final Guidance on Regulatory Principles for Model Risk Management issued 3 Dec 2026, not yet ingested).
  - **DPDPA (2023)**: Digital Personal Data Protection Act.
- **Source passages with every answer**: when the floor passes, the response lists the 5 retrieved chunks (source file, PDF page number, chunk text, fused retrieval score; not a probability). No regulation number is stored as metadata; regulation names inside an answer are written by the LLM and are not machine-checked.
- **Dynamic Multi-Agent Routing (LangGraph)**: Automatically routes incoming queries to either the compliance RAG pipeline or the quantitative volatility agent.
- **Real-Time Market Context Integration**: Interacts directly with the Volatility Intelligence Platform API to fetch live Nifty 50 volatility regimes, GARCH estimates, and Sharpe ratios.
- **Relevance floor**: if the top dense cosine of the 5 retrieved chunks is below 0.40, the bot refuses instead of answering. It stops far-off queries, not hallucination in general (see Limitations).

---

## 2. Why It Was Built

- **Manual Regulatory Inefficiency**: Legal and compliance teams at listed entities spend hours manually navigating dense regulatory gazettes, cross-referencing amendments, and searching keyword variants.
- **The LLM Hallucination Trap**: General-purpose LLMs (such as base ChatGPT or Gemini) frequently invent regulation numbers, misquote disclosure timelines, or produce plausible-sounding but legally invalid citations.
- **Bridging Compliance with Quantitative Risk**: Regulatory decisions (e.g. margin requirements, takeover open offers, risk-weighted capital adequacy) are inextricably tied to prevailing market volatility. Integrating compliance RAG with quantitative volatility APIs unifies these workflows into a single interface.

---

## 3. System Architecture

```text
                                    User Query
                                         │
                                         ▼
                            ┌─────────────────────────┐
                            │   LangGraph Supervisor   │
                            │   (Conditional Router)   │
                            └────────────┬────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 │                                               │
                 ▼ Compliance / Statutory                        ▼ Market Volatility / Regime
    ┌───────────────────────────┐                   ┌───────────────────────────┐
    │         rag_agent         │                   │        quant_agent        │
    │                           │                   │                           │
    │  1. Hybrid Retrieval:     │                   │  Calls VIP REST API:      │
    │     • Dense (Qdrant ANN)  │                   │  • GET /forecast/latest   │
    │     • Sparse (BM25Okapi)  │                   │  • GET /backtest          │
    │  2. Hybrid Fusion:        │                   │                           │
    │     • 60% Dense + 40% BM25│                   │  Groq formats real-time   │
    │     • Top-5 chunks        │                   │  regimes & volatility     │
    │  3. Floor: dense >= 0.40  │                   │                           │
    │  4. Groq LLM reasoning:   │                   │                           │
    │     • Grounded extraction │                   │                           │
    │     • Citations appended  │                   │                           │
    └─────────────┬─────────────┘                   └─────────────┬─────────────┘
                  │                                               │
                  └───────────────────────┬───────────────────────┘
                                          ▼
                               FastAPI Backend (:8000)
                                 POST /query  (JSON)
                                          │
                                          ▼
                             Next.js 14 Frontend (:3000)
                             (Tailwind Dark Mode Console)
```

---

## 4. Tech Stack & Libraries

| Library / Tool | requirements.txt | Purpose | Note |
|---|---|---|---|
| **Python** | 3.11 (render.yaml 3.11.9, Dockerfile 3.11-slim) | Backend runtime | Evaluation runs used 3.11.18 |
| **LangGraph** | `>=0.1.0` | Multi-agent orchestration | StateGraph: supervisor -> rag_agent or quant_agent; evaluation runs used 1.2.24 |
| **qdrant-client** | `>=1.9.0` | Vector store client | Cosine search on Qdrant Cloud or an embedded local store (`./qdrant_data`); evaluation runs used 1.20.0 |
| **fastembed** | `>=0.3.0` | Dense embeddings | ONNX runtime, `all-MiniLM-L6-v2` (384-dim); evaluation runs used 0.9.1. No PyTorch in the venv (checked); RAM use not measured |
| **rank-bm25** | `>=0.2.2` | Sparse retrieval | Okapi BM25 over the same chunks, built in memory at startup; stop-word filter, no stemming; evaluation runs used 0.2.2 |
| **PyMuPDF** | `>=1.24.0` | PDF text extraction | Imported as `pymupdf`; text layer only; installed version not recorded in the eval runs |
| **langchain-groq** | `>=0.1.0` | LLM client | Calls `openai/gpt-oss-120b` on Groq (answers and eval judge); evaluation runs used 1.2.1; speed not measured |
| **FastAPI** | `>=0.111.0` | REST backend | `/query`, `/health`, `/eval-summary`; Pydantic validation; OpenAPI docs at `/docs` |
| **Next.js** | `^14.2.21` (frontend/package.json) | Frontend | React 18 chat UI with health polling for Render cold starts |
| **Tailwind CSS** | `^3.4.16` (frontend/package.json) | Frontend styling | Dark theme |
| **ragas** | `>=0.1.0` (requirements-dev.txt only) | Not used | The generation eval is a custom LLM-judge script (`scripts/eval_rag.py`), not the ragas library |
| **pytest** | `>=8.0.0` (requirements-dev.txt) | Tests | 22 hermetic offline tests (retriever 6, agents 10, API 6; 0 skips) |

The table lists requirements.txt lower bounds; installed versions of each evaluation run are in `run.packages` of the eval json files.

---

## 5. Data

- **Corpus Scope**: 5 real PDFs in `data/`, 829 pages in total (versions as stated in the `run.corpus_note` of `eval/*.json`):
  - `sebi_lodr_2015.pdf`: SEBI LODR Regulations, 2015, amended to 22 Jan 2026 (231 pages).
  - `sebi_sast_regulations.pdf`: SEBI SAST Regulations, 2011, as of 5 Dec 2025 (79 pages).
  - `sebi_icdr_2018.pdf`: SEBI ICDR Regulations, 2018, as of 5 Dec 2025 (482 pages).
  - `rbi_model_risk_guidance_draft_2026.pdf`: RBI Guidance on Regulatory Principles for Model Risk Management, 2026, June 2026 **draft, not final** (16 pages).
  - `dpdpa_2023.pdf`: Digital Personal Data Protection Act, 2023 (gazette 11 Aug 2023) (21 pages).
- **Volume**: 829 pages -> 4489 clause/heading-aware chunks (`n_chunks` in `eval/retrieval_report.json`; corpus SHA-256 `8706be4a5d4752d0cb2044efca940f0d563e0927558fa1a203abfcb2a1cd2d2e`).
- **Provenance**: all five PDFs were downloaded on 30 Nov 2026 from the publishers' pages below. Date range of the text: the amendment dates above (latest 22 Jan 2026); the RBI text is a June 2026 draft (its page is dated "June xx, 2026").
  - SAST: https://www.sebi.gov.in/legal/regulations/dec-2025/securities-and-exchange-board-of-india-substantial-acquisition-of-shares-and-takeovers-regulations-2011-last-amended-on-december-5-2025-_98643.html
  - ICDR: https://www.sebi.gov.in/legal/regulations/dec-2025/securities-and-exchange-board-of-india-issue-of-capital-and-disclosure-requirements-regulations-2018-last-amended-on-december-05-2025-_98695.html
  - LODR: https://www.sebi.gov.in/legal/regulations/jan-2026/securities-and-exchange-board-of-india-listing-obligations-and-disclosure-requirements-regulations-2015-last-amended-on-january-22-2026-_99375.html
  - DPDP Act 2023: https://www.meity.gov.in/static/uploads/2024/06/2bf1f0e9f04e6fb4f8fef35e82c42aa5.pdf
  - RBI draft (PDF): https://rbidocs.rbi.org.in/rdocs/Content/PDFs/DRAFTGUIDANCE24062026FF12A4FF7BC84E8887009D5C5365F8BF.PDF (page: https://www.rbi.org.in/Scripts/bs_viewcontent.aspx?Id=5089)
- **Chunking Strategy**: Cross-page clause- and heading-aware chunking (`[Doc | Chapter | Regulation Heading]` prefix), target 720 characters per chunk, 110-character overlap trimmed to a whole word by `_word_safe_tail()`. Small-font amendment footnotes (below 0.92 x body size) and running gazette headers are stripped before chunking.
- **Embeddings**: `all-MiniLM-L6-v2` (384-dimensional dense vectors normalized for cosine similarity).
- **Indexing**: collection `sebi_rbi_docs` (4489 points) in Qdrant Cloud, or an embedded local store in `./qdrant_data` when `QDRANT_URL` and `QDRANT_API_KEY` are not both set. The BM25Okapi index and stored dense vectors are loaded into memory at startup.

---

## 6. Step-by-Step Pipeline

1. **Ingestion & Extraction (`scripts/ingest_docs.py`)**: Parse each PDF with PyMuPDF, strip running gazette headers and small-font amendment footnotes (`< 0.92x` body size), and track document, chapter, and regulation headings (`[Doc | Chapter | Regulation Heading]` prefix) alongside file name and PDF page number.
2. **Cross-Page Clause- & Heading-Aware Chunking**: Group clauses across page breaks into 720-character target chunks with 110-character overlap, trimming overlaps to whole-word boundaries via `_word_safe_tail()`.
3. **Dense & Sparse Indexing**: Embed text chunks using `fastembed` (`all-MiniLM-L6-v2`); upload vectors to Qdrant (cloud or local store); the BM25Okapi index is built in memory at API startup from the stored chunk texts.
4. **Query Classification**: Incoming user query hits the LangGraph Supervisor; routed to `quant_agent` if market keywords are present and no regulator name (SEBI, RBI, LODR, ...) is; otherwise an LLM classifies it, and `rag_agent` is the default if that call fails.
5. **Hybrid Retrieval**:
   - Dense retrieval: top 15 chunks by cosine similarity from Qdrant.
   - Sparse retrieval: top 15 chunks by BM25 (stop-word filter, no stemming).
   - Fused score over the union of both candidate lists (each candidate is scored on both signals; BM25_norm = BM25 / max BM25 among the candidates): $\text{Score} = 0.60 \times \text{Dense} + 0.40 \times \text{BM25}_{\text{norm}}$.
6. **Relevance Floor Guardrail**: Take the highest dense cosine among the 5 retrieved chunks; if it is below `RAG_RELEVANCE_THRESHOLD` (default 0.40), return the refusal text with no sources. Otherwise all 5 chunks go to the LLM (chunks are not filtered one by one).
7. **Synthesis & Citation**: Send the 5 passages to the Groq LLM with a prompt that restricts it to the context and asks it to cite regulation names, sections and pages found in the context. The JSON `sources` list carries source file, PDF page, chunk text and fused score. Citations inside the answer text are written by the LLM and are not machine-checked.
8. **Frontend Rendering**: Display the answer and the retrieved chunks (file, page, fused score) on the Next.js dark-mode interface.

---

## 7. Problems Faced & How We Solved Them

*Cause and impact descriptions are development observations, not measurements, unless a saved run is named (`eval/history/`).*

| Problem | Impact | How We Got Around It |
|---|---|---|
| **BM25 stop-word score inflation** | Common English words ("the", "of", "and") dominated BM25 scoring, ranking irrelevant chunks above actual regulatory matches | Implemented a **custom English stop-word filter** in the BM25 tokenizer, removing frequency-distorting stop words before BM25 scoring |
| **Mid-word chunk splitting** | Naive character-level chunking sliced words in half (e.g., "Regulation 38" split into "ulation 38"), corrupting both retrieval indexing and answer readability | Built `_word_safe_tail()` function that enforces **whole-word boundary trimming** at chunk overlaps, so no overlap starts mid-word (unit-tested in `tests/test_retriever.py`) |
| **Memory budget on the Render free tier (512MB)** | Assumed that PyTorch-based embeddings would not fit; no OOM event or RAM measurement was recorded | Used `fastembed` (ONNX runtime, `all-MiniLM-L6-v2`); no PyTorch in the venv (checked). RAM use on Render was not measured |
| **Out-of-scope queries still answered** | The first floor (fused score 0.35) passed 11 of 12 off-topic queries | Moved the floor to the top dense cosine of the 5 retrieved chunks, threshold 0.40: refuses far-off queries, not near-domain ones (see Limitations) |
| **Groq downtime / rate limiting** | An LLM exception would otherwise surface as an error | Primary `openai/gpt-oss-120b` -> fallback `llama-3.3-70b-versatile` -> deterministic extract (first 400 characters of the top chunk plus sources); fallback chain is unit-tested in `tests/test_agents.py`. Other exceptions still return HTTP 500, and the 55 s timeout returns 504 |
| **Fusion bug** | Candidates found by only one retriever got 0 on the other signal, and the candidate list was cut at 20 | Every candidate is now scored on both signals, no cut. Dev set: Recall@5 8/11 -> 9/11, MRR 0.5909 -> 0.6545 (`eval/history/dev_pre_fusion.json`, `dev_post_fusion.json`; the dev set was tuned on) |
| **Dense-only search missing exact statutory terms** | Semantic search alone could miss precise statutory citations like "Regulation 38" or "Section 8(1)(j)" | Added **BM25 sparse retrieval** alongside dense Qdrant search, fused with weighted scoring ($0.60 \times \text{Dense} + 0.40 \times \text{BM25}_{\text{norm}}$) to catch both paraphrased concepts and exact statutory numbers |

---

## 8. Results & Evaluation

<!-- EVAL_RESULTS:START -->
### Retrieval quality (`scripts/eval_retrieval.py`, `scripts/eval_heldout.py`)

Hit = a top-5 chunk from the expected PDF contains the target statutory phrase. Every row below comes from one saved run on the clause- and heading-aware corpus (**4489 chunks**, SHA-256 `8706be4a5d`):

| Question set | n | Recall@5 | MRR | Status of the set | Saved run |
|---|:---:|:---:|:---:|---|---|
| Dev set RC-01..11 | 11 | 9/11 (0.8182) | 0.6818 | tuned on: regression check only | `eval/retrieval_report.json` |
| Held-out 1, HO-1..6 | 6 | 5/6 (0.8333) | 0.5417 | partly used for diagnosis | `eval/heldout1_clause.json` |
| Held-out 2, HO-7..12 | 6 | 5/6 (0.8333) | 0.7000 | clean held-out benchmark | `eval/heldout2_clause.json` |
| **Held-out 1+2** | 12 | **10/12** | **0.6208** (mean of the two runs) | headline retrieval benchmark | `eval/heldout1_clause.json`, `eval/heldout2_clause.json` |

Cross-page clause/heading-aware chunking (`[Doc | Chapter | Regulation Heading]` prefix, 720-char clause budget, 110-char word-safe overlap) resolved the prior `RC-01` cross-page split (now Rank 1) and the `RAG-04` / `RC-04` LODR Reg 17/62D mid-clause truncation (now Rank 1), lifting combined Held-out MRR from `0.4319` to `0.6208`. Remaining misses at k=5: RC-02, RC-03, HO-6, HO-11.

### Generation quality (custom LLM judge; `scripts/eval_rag.py`)

Saved Groq LLM-judge run (`eval/ragas_report.json`, `openai/gpt-oss-120b`, `2026-12-01T08:34:51+00:00`, `3868`-chunk pre-rechunk baseline; requires live `GROQ_API_KEY` network access via `python scripts/eval_rag.py` to refresh):

| Metric | Saved score | Target | Note |
|---|:---:|:---:|---|
| **Faithfulness** | **0.738** | > 0.85 | Pre-rechunk run (`RAG-01`/`RAG-02` retrieval misses scored 0.0) |
| **Answer Relevancy** | **0.694** | > 0.80 | `RAG-04` truncation fixed & covered by `test_rag04_lodr_board_composition_chunking_and_retrieval` |
| **Context Recall** | **0.730** | > 0.85 | Self-judged 0-1 ratings (`n = 10`) |

### Claim Table

| Claim | Evidence file | Caveat |
|---|---|---|
| Clause/heading-aware ingestion produces 4489 chunks across 5 official Indian regulatory PDFs (829 pages) | `scripts/ingest_docs.py`, `eval/retrieval_report.json` | RBI text is the June 2026 draft MRM guidance; plain-text PyMuPDF layer |
| Held-out Recall@5 is 10/12 with mean MRR 0.6208 (clean Held-out 2 MRR 0.7000) | `eval/heldout1_clause.json`, `eval/heldout2_clause.json` | Small evaluation sets (12 held-out, 11 dev); exact-phrase hit definition |
| LODR Reg 17 / 62D board-composition clause is never truncated mid-sentence (`>=50%` non-executive preserved) | `tests/test_retriever.py`, `tests/test_agents.py` | Saved `eval/ragas_report.json` is from the pre-rechunk Groq run; refresh requires live Groq API access |
| `/health` reports Qdrant readiness (`qdrant_ok`, `chunks_loaded`) and degrades cleanly when empty | `backend/main.py`, `tests/test_api.py` | Local `./qdrant_data` supports single-process lock; multi-worker deploys use Qdrant Cloud |
| 22/22 unit & API tests run 100% offline with 0 skips and no HuggingFace/Groq network calls | `tests/conftest.py`, `.github/workflows/ci.yml` | Deterministic projection embedder used in offline unit tests |
<!-- EVAL_RESULTS:END -->

### Automated test suite (22 passed, 0 skipped, 100% offline)

```bash
python -m pytest tests/ -v
python scripts/render_readme.py --check
```

| Test Module | Tests | Verifications |
|---|:---:|---|
| `test_retriever.py` | 6 | Five results returned, scores sorted, keyword retrieval, `_word_safe_tail`, chunking without broken words, `RAG-04` LODR Reg 17/62D non-truncation & retrieval |
| `test_agents.py` | 10 | Graph compiles, supervisor fast-paths (RAG and quant), RAG graph run, floor refusals (weather, cricket, recipe), on-topic query not refused, quant v2 endpoint check, mocked LLM + `llama-3.3-70b-versatile` fallback chain |
| `test_api.py` | 6 | `/`, `/health` (`qdrant_ok` + `chunks_loaded` + degraded mode), `/query` (compliance and quant), `/eval-summary`, 422 validation |

---

## 9. Project Structure

```text
sebi-rag-bot/
├── backend/
│   ├── main.py              # FastAPI app: /query, /health, /eval-summary, /docs
│   ├── agents.py            # LangGraph multi-agent system (supervisor → rag_agent / quant_agent)
│   └── retriever.py         # HybridRetriever: Qdrant dense + BM25 sparse + hybrid scoring
├── frontend/
│   ├── pages/index.tsx      # Next.js chat UI with health indicator, citations, eval panel
│   ├── styles/globals.css   # Tailwind dark theme
│   ├── vercel.json          # Vercel deployment config
│   └── package.json
├── scripts/
│   ├── create_sample_docs.py  # Writes SYNTHETIC demo PDFs to data_demo/ (never used for reported numbers)
│   ├── ingest_docs.py         # PDF text extraction → clause/heading chunking → embedding → Qdrant upsert
│   ├── eval_retrieval.py      # Dev retrieval benchmark (Recall@5, MRR)
│   ├── eval_heldout.py        # Held-out retrieval benchmark (HO-1..12)
│   ├── eval_rag.py            # Custom LLM-judge evaluation (faithfulness, relevancy, context recall)
│   └── render_readme.py       # Syncs & verifies <!-- EVAL_RESULTS --> block in README.md (--check)
├── data/                    # Regulatory source PDFs
│   ├── sebi_lodr_2015.pdf
│   ├── sebi_sast_regulations.pdf
│   ├── sebi_icdr_2018.pdf
│   ├── rbi_model_risk_guidance_draft_2026.pdf
│   └── dpdpa_2023.pdf
├── eval/                    # Saved runs: retrieval_report.json (dev), heldout1_clause.json, heldout2_clause.json, ragas_report.json, history/
│   ├── heldout1_clause.json
│   ├── heldout2_clause.json
│   ├── ragas_report.json
│   └── retrieval_report.json
├── tests/                   # Hermetic offline pytest suite (22 tests)
│   ├── conftest.py
│   ├── test_retriever.py
│   ├── test_agents.py
│   └── test_api.py
├── .github/workflows/ci.yml # GitHub Actions CI (render_readme.py --check + pytest)
├── .env.example             # Environment variable template
├── Dockerfile               # Python 3.11 container definition
├── docker-compose.yml       # Local multi-service orchestration
├── fresh_clone_test.sh      # Clean-clone verification script
├── LICENSE                  # MIT License
├── pytest.ini               # Pytest configuration
├── render.yaml              # Render Blueprint deployment manifest
├── requirements-dev.txt     # Dev/test dependencies (pytest, ragas)
└── requirements.txt         # Production dependencies
```

---

## 10. Getting Started

### Prerequisites

- Python 3.11 or higher
- Node.js 18+ (for frontend)
- Groq API Key ([console.groq.com](https://console.groq.com))
- Optional: Qdrant Cloud (`QDRANT_URL` and `QDRANT_API_KEY`). Without both, the app uses an embedded local store in `./qdrant_data` (one process at a time)

### 1. Backend Setup

```bash
git clone https://github.com/RaajitSingh1306/sebi-rag-bot.git
cd sebi-rag-bot

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# Install dependencies (add requirements-dev.txt for pytest / eval checks)
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Configure environment variables
cp .env.example .env
# Edit .env with your GROQ_API_KEY, QDRANT_URL, QDRANT_API_KEY

# Ingest and index regulatory corpus
# Put the five source PDFs in data/ (names and versions: Section 5).
# scripts/create_sample_docs.py only writes SYNTHETIC demo PDFs to data_demo/; it never touches data/.
python scripts/ingest_docs.py   # deletes and refills the sebi_rbi_docs collection

# Run tests
pytest tests/ -v

# Launch FastAPI backend
uvicorn backend.main:app --reload --port 8000
```

### 2. Frontend Setup

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` to interact with the dark-mode compliance console.

### 3. Docker (Alternative)

```bash
docker compose build
docker compose up
```

---

## 11. API Reference

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service metadata and endpoint catalog |
| `GET` | `/health` | Liveness and health check |
| `POST` | `/query` | Execute multi-agent RAG / quant workflow |
| `GET` | `/eval-summary` | Serves `eval/ragas_report.json` (custom LLM-judge run) |

### Sample Request (`POST /query`)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Within how many hours must a listed entity disclose a Schedule III Part A event?"}'
```

### Sample Response (`200 OK`)

> Captured from the live Render service (commit 8c9584a, 2026-12-02), not hand-written. Chunk text is cut to 150 characters and scores are rounded to 4 places.

```json
{
  "answer": "A listed entity must disclose a Schedule\u202fIII\u202fPart\u202fA event **within 12\u202fhours of the occurrence of the event or information when the event originates within the listed entity, and within 24\u202fhours when the event originates outside the listed entity**\u3010Source\u202f2:\u202fsebi_lodr_2015.pdf\u202f(Page\u202f58)\u3011.  \n\n*If the disclosure is made after the prescribed timeline, the entity must also provide an explanation for the delay (see Source\u202f1,\u202fPage\u202f145).*",
  "sources": [
    {
      "source": "sebi_lodr_2015.pdf",
      "page": 145,
      "text": "in Part E of Schedule III, as soon as reasonably possible but not later than twenty four hours from occurrence of the event or information: Provided t",
      "score": 0.8302
    },
    {
      "source": "sebi_lodr_2015.pdf",
      "page": 58,
      "text": "minutes or three hours, as applicable, from closure of such meeting for the day on which it has been considered.] (ii) twelve hours from the occurrenc",
      "score": 0.795
    },
    {
      "source": "sebi_lodr_2015.pdf",
      "page": 58,
      "text": "shall be made to the stock exchange(s) within seventy-two hours of receipt of the notice by the listed entity:] Provided [further] that disclosure wit",
      "score": 0.7444
    },
    {
      "source": "sebi_lodr_2015.pdf",
      "page": 61,
      "text": "(12) In case where an event occurs or an information is available with the listed entity, which has not been indicated in Para A or B of Part A of Sch",
      "score": 0.6954
    },
    {
      "source": "sebi_lodr_2015.pdf",
      "page": 58,
      "text": "closes after normal trading hours of that day but more than three hours before the beginning of the normal trading hours of the next trading day, the ",
      "score": 0.6819
    }
  ],
  "agent_used": "rag_agent"
}
```

---

## 12. Deployment

### Backend on Render
- The live service builds from the `Dockerfile` (Docker runtime, as the Render build log shows); `render.yaml` describes a Python-runtime service and is not what the live service uses.
- Start command (Dockerfile): `uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}`.
- Set environment variables: `GROQ_API_KEY`, `GROQ_MODEL`, `P1_API_URL`, `QDRANT_URL`, `QDRANT_API_KEY`. Without `QDRANT_URL` and `QDRANT_API_KEY` the host has no index and every query is refused. `RAG_RELEVANCE_THRESHOLD` is optional (default 0.40).

### Frontend on Vercel
- Root directory set to `frontend`.
- Environment variable: `NEXT_PUBLIC_API_URL=https://sebi-rag-bot.onrender.com`.
- Includes automatic polling retry logic to handle Render free-tier cold starts gracefully.

---

## 13. Connected Portfolio Projects

- [Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform)
- [Credit Default Predictor](https://github.com/RaajitSingh1306/Credit-Default-Predictor)
- [ThreatMind](https://github.com/RaajitSingh1306/ThreatMind)
- [NSEI Daily Stock Pipeline](https://github.com/RaajitSingh1306/NSEI-Daily-Stock-Pipeline)
- [Nifty Sector Rotation](https://github.com/RaajitSingh1306/Nifty-Sector-Rotation)

---

## 14. Limitations & Known Issues

- **Corpus Breadth**: Indexed with 5 representative statutory frameworks rather than the complete gazette of SEBI Master Circulars and legal precedents.
- **Text-Only Extraction**: PyMuPDF extracts plain-text paragraphs; complex financial ratio tables, schedules, and penalty formulas are not extracted via computer vision / table transformer models.
- **In-Memory BM25 Index**: The BM25 index is loaded into memory on worker startup from Qdrant scroll; it lacks persistent disk serialization.
- **Relevance floor is shallow**: it gates on the top dense cosine only. In a calibration run (k=5; results not saved to json) 33 on-topic questions scored >= 0.489, 4 far-off queries <= 0.249, and 8 near-domain queries 0.239 to 0.506; at 0.40 it refused 0/33 on-topic, 4/4 far-off and 5/8 near-domain. SEBI chairman salary, RBI repo rate and a Reliance share price still pass; only the prompt instruction (unmeasured) stands between those and an answer.
- **Retrieval misses**: on the current 4489-chunk clause/heading-aware corpus (`eval/heldout1_clause.json`, `eval/heldout2_clause.json`), held-out Recall@5 is `10/12` with combined mean MRR `0.6208`; remaining misses at k=5 are `RC-02`, `RC-03`, `HO-6`, and `HO-11`.
- **No BM25 stemming**: inflected forms ("allotted" vs "allotment") do not match in the sparse signal.
- **Tiny evaluation sets**: 11 dev, 12 held-out and 10 generation questions. One question moves Recall@5 by 8 to 9 points; no confidence intervals.
- **Self-judged generation scores**: the same model answers and judges, the judge parser takes the first number in a reply, sampling is unseeded (run-to-run gap about 0.06), and all three scores are below their own targets.
- **Negative result**: raising chunk overlap from 64 to 200 helped the dev set and hurt held-out 2 (5/6 -> 3/6); reverted.
- **Corpus & pre-rechunk generation baseline**: the current Qdrant/BM25 corpus has `4489` clause/heading-aware chunks (`eval/retrieval_report.json`), while the saved `eval/ragas_report.json` LLM-judge run was captured before the rechunk (`3868`-chunk baseline) and requires a live `GROQ_API_KEY` to refresh.
- **Source quality**: the RBI document in the corpus is a June 2026 draft (final RBI MRM guidance was issued on 3 Dec 2026 and is not yet ingested). Footnote stripping is by font size and leaves residual fragments (10 in ICDR, 4 in LODR). `page` is the PDF page index, not the printed page number.
- **Citations are not verified**: regulation names in an answer are written by the LLM; the code checks nothing.
- **Qdrant connection degradation**: `/health` reports `qdrant_ok` and `chunks_loaded` and returns status `degraded` when Qdrant is unreachable or empty (unit-tested in `tests/test_api.py`), though the in-memory chunk/BM25 index is still loaded once per process at startup.
- **Single-Turn Context**: Operates primarily as a single-turn Q&A engine; does not maintain multi-turn conversational coreference resolution across separate legal acts.

---

## 15. Roadmap / Future Expansion

- [ ] **BM25 stemming**: not planned for this release.
- [x] **Heading-prefixed chunks**: implemented via `[Doc | Chapter | Regulation Heading]` prefix and cross-page clause chunking in `scripts/ingest_docs.py`.
- [ ] **Judge-parser check**: compare the first-number parse against the raw judge replies (RAG-04 relevancy 0.2): not planned for this release.
- [ ] **Ingest Final RBI MRM Guidance (3 Dec 2026)**: Replace the June 2026 draft PDF in the Qdrant/BM25 corpus with the final 3 Dec 2026 RBI text and re-run held-out retrieval checks.
- [ ] **Full Gazette Ingestion**: Expand corpus to encompass full SEBI Master Circulars, PIT (Prohibition of Insider Trading), and AIF regulations.
- [ ] **Table-Aware Document Extraction**: Integrate Table Transformer / Camelot for structural extraction of financial ratio tables and disclosure matrices.
- [ ] **Two-Stage Cross-Encoder Reranking**: Deploy a cross-encoder (`bge-reranker-large`) over top-20 hybrid candidates to optimize top-5 precision.
- [ ] **Multi-Hop Knowledge Graph (GraphRAG)**: Construct entity relation graphs connecting cross-statutory provisions between SEBI LODR, Companies Act 2013, and RBI Master Directions.
- [ ] **Session & Thread Memory**: Implement persistent multi-turn conversational memory backed by Redis session storage.

---

## 16. License & Disclaimer

### License
This project is licensed under the [MIT License](LICENSE).

### Disclaimer
This system is intended strictly for educational research and compliance decision support. It does not constitute formal legal counsel or statutory advice.
