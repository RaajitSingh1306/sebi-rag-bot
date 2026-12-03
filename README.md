# SEBI RAG Bot — Multi-Agent Compliance & Volatility Intelligence

[![Tests](https://img.shields.io/badge/tests-20%2F20%20passed-brightgreen)](#8-results--evaluation)
[![Faithfulness](https://img.shields.io/badge/faithfulness%20%28custom%20LLM%20judge%2C%20n%3D10%29-0.738-orange)](#8-results--evaluation)
[![Held-out Recall@5](https://img.shields.io/badge/held--out%20Recall%405-10%2F12-blue)](#8-results--evaluation)
[![Deploy on Render](https://img.shields.io/badge/Deploy%20to-Render-46E3B7)](#12-deployment)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#16-license--disclaimer)

| Resource | URL |
|---|---|
| **Live Web Application** | [https://sebi-rag-bot.vercel.app](https://sebi-rag-bot.vercel.app) |
| **Interactive API Docs** | [https://sebi-rag-bot.onrender.com/docs](https://sebi-rag-bot.onrender.com/docs) |
| **Health Check Endpoint** | [https://sebi-rag-bot.onrender.com/health](https://sebi-rag-bot.onrender.com/health) |

A portfolio project: a **multi-agent compliance and quantitative market intelligence app** that returns answers together with the retrieved source passages (file and page) for queries on Indian securities, corporate governance, banking risk, and data privacy regulations. Built with **LangGraph**, **Qdrant (cloud or local store)**, **BM25Okapi**, **PyMuPDF**, and **Groq (`openai/gpt-oss-120b`)**, the system pairs dense semantic search with sparse keyword matching, applies a relevance floor that refuses far-off queries (see Limitations), and dynamically queries the [Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform) for live market risk intelligence.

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
  - **RBI draft guidance on model risk management** (June 2026 draft, not final).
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
    │     • Dense (Qdrant ANN)  │                   │  • GET /current           │
    │     • Sparse (BM25Okapi)  │                   │  • GET /stats             │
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
| **pytest** | `>=8.0.0` | Tests | 20 tests (retriever 5, agents 9, API 6); they need an ingested index, and one live-LLM test needs a Groq key |

The table lists requirements.txt lower bounds; installed versions of each evaluation run are in `run.packages` of the eval json files.

---

## 5. Data

- **Corpus Scope**: 5 real PDFs in `data/`, 829 pages in total (versions as stated in the `run.corpus_note` of `eval/*.json`):
  - `sebi_lodr_2015.pdf`: SEBI LODR Regulations, 2015, amended to 22 Jan 2026 (231 pages).
  - `sebi_sast_regulations.pdf`: SEBI SAST Regulations, 2011, as of 5 Dec 2025 (79 pages).
  - `sebi_icdr_2018.pdf`: SEBI ICDR Regulations, 2018, as of 5 Dec 2025 (482 pages).
  - `rbi_model_risk_guidance_draft_2026.pdf`: RBI Guidance on Regulatory Principles for Model Risk Management, 2026, June 2026 **draft, not final** (16 pages).
  - `dpdpa_2023.pdf`: Digital Personal Data Protection Act, 2023 (gazette 11 Aug 2023) (21 pages).
- **Volume**: 829 pages -> 3868 chunks (`n_chunks` in `eval/*.json`; corpus SHA-256 `001ec4914b75bf3e9f4a731e067e2ab881f67abf26fcb66a93cd0128a39cc2dc`). 12 of the 3868 chunks are exact duplicates (6 groups; ICDR pages 119 and 205 print the same clause); not removed.
- **Provenance**: all five PDFs were downloaded on 30 Nov 2026 from the publishers' pages below. Date range of the text: the amendment dates above (latest 22 Jan 2026); the RBI text is a June 2026 draft (its page is dated "June xx, 2026").
  - SAST: https://www.sebi.gov.in/legal/regulations/dec-2025/securities-and-exchange-board-of-india-substantial-acquisition-of-shares-and-takeovers-regulations-2011-last-amended-on-december-5-2025-_98643.html
  - ICDR: https://www.sebi.gov.in/legal/regulations/dec-2025/securities-and-exchange-board-of-india-issue-of-capital-and-disclosure-requirements-regulations-2018-last-amended-on-december-05-2025-_98695.html
  - LODR: https://www.sebi.gov.in/legal/regulations/jan-2026/securities-and-exchange-board-of-india-listing-obligations-and-disclosure-requirements-regulations-2015-last-amended-on-january-22-2026-_99375.html
  - DPDP Act 2023: https://www.meity.gov.in/static/uploads/2024/06/2bf1f0e9f04e6fb4f8fef35e82c42aa5.pdf
  - RBI draft (PDF): https://rbidocs.rbi.org.in/rdocs/Content/PDFs/DRAFTGUIDANCE24062026FF12A4FF7BC84E8887009D5C5365F8BF.PDF (page: https://www.rbi.org.in/Scripts/bs_viewcontent.aspx?Id=5089)
- **Chunking Strategy**: Built page by page (a chunk never crosses a page break); target 512 characters, 64-character overlap trimmed to a whole word by `_word_safe_tail()`. Small-font amendment footnotes are dropped by font size (below 0.92 x body size) before chunking; a dry run found residual fragments: 10 "w.e.f." in ICDR, 3 "w.e.f." and 1 "Inserted by" in LODR.
- **Embeddings**: `all-MiniLM-L6-v2` (384-dimensional dense vectors normalized for cosine similarity).
- **Indexing**: collection `sebi_rbi_docs` (3868 points) in Qdrant Cloud, or an embedded local store in `./qdrant_data` when `QDRANT_URL` and `QDRANT_API_KEY` are not both set. The BM25Okapi index is built in memory at startup from the stored chunk texts (stop-word filter, no stemming). Cloud and local gave identical ranks on both held-out sets (same corpus hash).

---

## 6. Step-by-Step Pipeline

1. **Ingestion & Extraction (`scripts/ingest_docs.py`)**: Parse each PDF page with PyMuPDF, drop small-font footnotes and page markers; the only metadata kept is file name and PDF page number (no regulation titles or numbers are extracted).
2. **Word-Safe Semantic Chunking**: Split each page's text into 512-character blocks with 64-character overlap, trimming overlaps to whole-word boundaries to avoid token fragmentation.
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
| **Groq downtime / rate limiting** | An LLM exception would otherwise surface as an error | Two LLM attempts (the second retries `openai/gpt-oss-120b`, the same model by default), then a deterministic extract (first 400 characters of the top chunk plus sources). Not unit-tested; 0 of 10 eval answers used it. Other exceptions still return HTTP 500, and the 55 s timeout returns 504 |
| **Fusion bug** | Candidates found by only one retriever got 0 on the other signal, and the candidate list was cut at 20 | Every candidate is now scored on both signals, no cut. Dev set: Recall@5 8/11 -> 9/11, MRR 0.5909 -> 0.6545 (`eval/history/dev_pre_fusion.json`, `dev_post_fusion.json`; the dev set was tuned on) |
| **Dense-only search missing exact statutory terms** | Semantic search alone could miss precise statutory citations like "Regulation 38" or "Section 8(1)(j)" | Added **BM25 sparse retrieval** alongside dense Qdrant search, fused with weighted scoring ($0.60 \times \text{Dense} + 0.40 \times \text{BM25}_{\text{norm}}$) to catch both paraphrased concepts and exact statutory numbers |

---

## 8. Results & Evaluation

### Retrieval quality (`scripts/eval_retrieval.py`, `scripts/eval_heldout.py`)

Hit = a top-5 chunk from the expected PDF contains a target phrase (string match, not a human relevance judgment). Every row is one saved run on the same corpus (3868 chunks, SHA-256 prefix `001ec4914b`):

| Question set | n | Recall@5 | MRR | Status of the set | Saved run |
|---|:---:|:---:|:---:|---|---|
| Dev set RC-01..11 | 11 | 9/11 (0.8182) | 0.6545 | tuned on: regression check only, not a result | `eval/retrieval_report.json` |
| Held-out 1, HO-1..6 | 6 | 5/6 (0.8333) | 0.4222 | partly used for diagnosis | `eval/heldout_final.json` |
| Held-out 2, HO-7..12 | 6 | 5/6 (0.8333) | 0.4417 | clean, not used for tuning | `eval/heldout2_final.json` |
| **Held-out 1+2** | 12 | **10/12** | 0.4319 (mean of the two runs) | the headline number | |

Cloud index (`sebi_rbi_docs`, 3868 points): ranks identical to local on both held-out sets (`eval/heldout_cloud.json`, `eval/heldout2_cloud.json`).

Misses at k=5: RC-01 (in a diagnosis run, not saved, the answer chunk ranked 20th: the clause is cut from its heading), RC-03, HO-5, HO-9.

Overlap experiment (rule fixed beforehand: keep overlap 200 only if held-out 2 stays >= 5/6 and MRR >= 0.4417): overlap 200 gave dev 10/11 (MRR 0.6848) but held-out 2 fell from 5/6 to 3/6, so it was **reverted to 64** (`eval/history/dev_overlap200.json`, `eval/heldout2_after.json`, `eval/heldout_after.json`).

Rerun (PowerShell: `$env:HELDOUT_QUESTIONS='eval/heldout2_questions.txt'`; `eval_heldout.py` refuses to overwrite an existing output file):

```bash
python scripts/eval_retrieval.py                          # dev set -> eval/retrieval_report.json
python scripts/eval_heldout.py eval/heldout_rerun.json    # held-out 1
HELDOUT_QUESTIONS=eval/heldout2_questions.txt python scripts/eval_heldout.py eval/heldout2_rerun.json   # held-out 2
```

### Generation quality (custom LLM judge, not the ragas library; `scripts/eval_rag.py`)

10 hand-written questions (RAG-01..10). The same model (`openai/gpt-oss-120b`) answers and judges, so scores carry self-judging bias. One run, `eval/ragas_report.json`: 2026-12-01 08:34 UTC, Python 3.11.18, Windows, local store, 3868 chunks; 0 failed judge calls, 0 fallback answers, 0 answers without sources.

| Metric | Score | Own target | Met? |
|---|:---:|:---:|---|
| **Faithfulness** | **0.738** | > 0.85 | No |
| **Answer Relevancy** | **0.694** | > 0.80 | No |
| **Context Recall** | **0.730** | > 0.85 | No |

An earlier run (`eval/history/rag_run_pre_floor.json`) gave 0.679 / 0.711 / 0.726, so run-to-run noise is about 0.06 (LLM sampling is unseeded). RAG-01 and RAG-02 are model refusals scored 0.0 on all three metrics: open-offer retrieval misses. RAG-04 scored 0.2 on relevancy in both runs while faithfulness and recall were 0.9 or higher; the raw judge replies were not inspected, and the judge parser takes the first number in a reply. Scores are 0-1 model ratings, not statistical estimates.

Rerun: `python scripts/eval_rag.py` (needs `GROQ_API_KEY`; overwrites `eval/ragas_report.json`; a rerun can differ). The API serves this file at `/eval-summary`.

### Automated test suite (20 passed)

```bash
pytest tests/ -v
```

| Test Module | Tests | Verifications |
|---|:---:|---|
| `test_retriever.py` | 5 | Five results returned, scores sorted, keyword retrieval, `_word_safe_tail`, chunking without broken words |
| `test_agents.py` | 9 | Graph compiles, supervisor routing (RAG and quant), RAG graph run, floor refusals (weather, cricket, recipe), on-topic query not refused, quant graph run, one live-LLM test (skipped without a key) |
| `test_api.py` | 6 | `/`, `/health`, `/query` (compliance and quant), `/eval-summary`, 422 on an empty question |

Last run: 20 passed in 32.0 s with a Groq key set (`eval/history/pytest_final.log`). The tests use the real index (local `./qdrant_data` or Qdrant Cloud) and call the live LLM when a key is present; they are not hermetic. There is no CORS test and no test of the LLM-failure fallback.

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
│   ├── ingest_docs.py         # PDF text extraction → chunking → embedding → Qdrant upsert
│   ├── eval_retrieval.py      # Retrieval benchmark (Recall@5, MRR)
│   └── eval_rag.py            # Custom LLM-judge evaluation (faithfulness, relevancy, context recall)
├── data/                    # Regulatory source PDFs
│   ├── sebi_lodr_2015.pdf
│   ├── sebi_sast_regulations.pdf
│   ├── sebi_icdr_2018.pdf
│   ├── rbi_model_risk_guidance_draft_2026.pdf
│   └── dpdpa_2023.pdf
├── eval/                    # Saved runs: retrieval_report.json (dev), heldout*_final.json, *_cloud.json, ragas_report.json (LLM judge), history/
│   ├── ragas_report.json
│   └── retrieval_report.json
├── tests/                   # Pytest suite (20 tests)
│   ├── test_retriever.py
│   ├── test_agents.py
│   └── test_api.py
├── .env.example             # Environment variable template
├── Dockerfile               # Python 3.11 container definition
├── docker-compose.yml       # Local multi-service orchestration
├── render.yaml              # Render Blueprint deployment manifest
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
cd "sebi-rag-bot"

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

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

> Captured from the live Render service (commit 8c9584a, 2026-12-02), not hand-written. Chunk text is cut to 150 characters and scores are rounded to 4 places. `agent_used` is `__end__` because both agents return it, so it does not name the agent that answered.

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
  "agent_used": "__end__"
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

- **[Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform)**: Flagship market intelligence API called directly by this bot's `quant_agent` to fetch real-time volatility regimes and forecasts.
- **[Credit Default Predictor](https://github.com/RaajitSingh1306/Credit-Default-Predictor)**: Machine learning loan default prediction system grounded in the RBI Model Risk Management guidelines indexed by this bot.
- **[ThreatMind](https://github.com/RaajitSingh1306/ThreatMind)**: Cybersecurity threat intelligence platform combining LangGraph ReAct agents, CVE RAG, and ensemble intrusion detection.
- **[Smart Grid IDS](https://github.com/RaajitSingh1306/SmartGridIDS)**: Hybrid ML intrusion detection and real-time TreeSHAP explainability engine for critical infrastructure.
- **[NSEI Daily Stock Pipeline](https://github.com/RaajitSingh1306/NSEI-Daily-Stock-Pipeline)**: Data lakehouse providing the upstream feature store for market indicators.
- **[Nifty Sector Rotation](https://github.com/RaajitSingh1306/Nifty-Sector-Rotation)**: Quantitative momentum strategy operating on Indian equity sectors.

---

## 14. Limitations & Known Issues

- **Corpus Breadth**: Indexed with 5 representative statutory frameworks rather than the complete gazette of SEBI Master Circulars and legal precedents.
- **Text-Only Extraction**: PyMuPDF extracts plain-text paragraphs; complex financial ratio tables, schedules, and penalty formulas are not extracted via computer vision / table transformer models.
- **In-Memory BM25 Index**: The BM25 index is loaded into memory on worker startup from Qdrant scroll; it lacks persistent disk serialization.
- **Relevance floor is shallow**: it gates on the top dense cosine only. In a calibration run (k=5; results not saved to json) 33 on-topic questions scored >= 0.489, 4 far-off queries <= 0.249, and 8 near-domain queries 0.239 to 0.506; at 0.40 it refused 0/33 on-topic, 4/4 far-off and 5/8 near-domain. SEBI chairman salary, RBI repo rate and a Reliance share price still pass; only the prompt instruction (unmeasured) stands between those and an answer.
- **Retrieval misses**: held-out Recall@5 is 10/12, MRR 0.4319; known misses RC-01, RC-03, HO-5, HO-9. Chunks are built per page, so a clause that continues over a page break is split and may lose its heading.
- **No BM25 stemming**: inflected forms ("allotted" vs "allotment") do not match in the sparse signal.
- **Tiny evaluation sets**: 11 dev, 12 held-out and 10 generation questions. One question moves Recall@5 by 8 to 9 points; no confidence intervals.
- **Self-judged generation scores**: the same model answers and judges, the judge parser takes the first number in a reply, sampling is unseeded (run-to-run gap about 0.06), and all three scores are below their own targets.
- **Negative result**: raising chunk overlap from 64 to 200 helped the dev set and hurt held-out 2 (5/6 -> 3/6); reverted.
- **Duplicate chunks**: 12 of 3868 chunks are exact duplicates (6 groups).
- **Source quality**: the RBI document is a June 2026 draft, not final. Footnote stripping is by font size and leaves residual fragments (10 in ICDR, 4 in LODR). `page` is the PDF page index, not the printed page number.
- **Citations are not verified**: regulation names in an answer are written by the LLM; the code checks nothing.
- **quant_agent defaults**: when the Volatility API omits Sharpe or drawdown fields, `quant_agent` substitutes hard-coded constants (0.968, 0.873, -25.92%) and presents them as data. Treat quant answers as unverified unless the API returned the fields.
- **Silent index failure**: if Qdrant rejects or drops the connection, the retriever only prints a warning, `/health` stays green and every query gets the refusal text. Seen on Render on 2026-12-02: a wrong `QDRANT_API_KEY` returned 403; fixed by re-entering the key and redeploying (the chunk list is loaded once per process).
- **`agent_used` is not informative**: both agents return `__end__`, so the UI badge cannot tell a quant answer from a RAG answer (by code reading).
- **Single-Turn Context**: Operates primarily as a single-turn Q&A engine; does not maintain multi-turn conversational coreference resolution across separate legal acts.

---

## 15. Roadmap / Future Expansion

- [ ] **BM25 stemming**: not planned for this release.
- [ ] **Heading-prefixed chunks** (prepend the regulation heading to each chunk): not planned for this release.
- [ ] **Judge-parser check**: compare the first-number parse against the raw judge replies (RAG-04 relevancy 0.2): not planned for this release.
- [ ] **Full Gazette Ingestion**: Expand corpus to encompass full SEBI Master Circulars, PIT (Prohibition of Insider Trading), and AIF regulations.
- [ ] **Table-Aware Document Extraction**: Integrate Table Transformer / Camelot for structural extraction of financial ratio tables and disclosure matrices.
- [ ] **Two-Stage Cross-Encoder Reranking**: Deploy a cross-encoder (`bge-reranker-large`) over top-20 hybrid candidates to optimize top-5 precision.
- [ ] **Multi-Hop Knowledge Graph (GraphRAG)**: Construct entity relation graphs connecting cross-statutory provisions between SEBI LODR, Companies Act 2013, and RBI Master Directions.
- [ ] **Session & Thread Memory**: Implement persistent multi-turn conversational memory backed by Redis session storage.

---

## 16. License & Disclaimer

### License
This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).

### Disclaimer
This system is intended strictly for educational research and compliance decision support. It does not constitute formal legal counsel or statutory advice.
