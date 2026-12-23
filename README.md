# SEBI RAG Bot — Compliance & Volatility Q&A

**Status:** Partial   ·   **Demo:** none   ·   **Repo:** [GitHub](https://github.com/RaajitSingh1306/sebi-rag-bot)

Answers questions on Indian securities, corporate governance, banking model risk, and data-privacy regulations with retrieved source passages (file and page), and routes market-risk queries to the [Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform). On the current 4,489-chunk clause/heading-aware index, hybrid dense+BM25 retrieval reaches **19/20 Recall@5** (MRR `0.8083`) on the 20-question **agent-written** Held-out 3 set (run once; not truly blind, as 7 of 20 questions share 6+ consecutive words with the source PDFs). On the earlier 12-question set (`HO-1..12`), it scored **10/12** (`0.6208` MRR vs `0.4319` pre-rechunk), though Held-out 2 is no longer clean because it was used to reject the 200-char overlap. Saved LLM-judge faithfulness (`0.738`, `eval/ragas_report.json`) is **stale** (captured on the earlier 3,868-chunk index before rechunking).

## Problem

Legal and compliance teams at listed Indian entities must look up exact disclosure timelines, thresholds, and statutory clauses across dense regulatory PDFs, where general-purpose LLMs often hallucinate regulation numbers. This project supports **grounded regulatory lookup with source passages** and live market-regime context for compliance analysts and quant researchers.

## Dataset

Five official Indian regulatory PDFs in `data/` (829 pages total → 4,489 chunks, SHA-256 `8706be4a5d`):

| File | Document | Version / Pages | Source |
| --- | --- | --- | --- |
| `sebi_lodr_2015.pdf` | SEBI LODR Regulations, 2015 | Amended 22 Jan 2026 (231 pp.) | [SEBI](https://www.sebi.gov.in/legal/regulations/jan-2026/securities-and-exchange-board-of-india-listing-obligations-and-disclosure-requirements-regulations-2015-last-amended-on-january-22-2026-_99375.html) |
| `sebi_sast_regulations.pdf` | SEBI SAST Regulations, 2011 | As of 5 Dec 2025 (79 pp.) | [SEBI](https://www.sebi.gov.in/legal/regulations/dec-2025/securities-and-exchange-board-of-india-substantial-acquisition-of-shares-and-takeovers-regulations-2011-last-amended-on-december-5-2025-_98643.html) |
| `sebi_icdr_2018.pdf` | SEBI ICDR Regulations, 2018 | As of 5 Dec 2025 (482 pp.) | [SEBI](https://www.sebi.gov.in/legal/regulations/dec-2025/securities-and-exchange-board-of-india-issue-of-capital-and-disclosure-requirements-regulations-2018-last-amended-on-december-05-2025-_98695.html) |
| `rbi_model_risk_guidance_draft_2026.pdf` | RBI Model Risk Management Guidance | **June 2026 draft** (16 pp.) | [RBI](https://rbidocs.rbi.org.in/rdocs/Content/PDFs/DRAFTGUIDANCE24062026FF12A4FF7BC84E8887009D5C5365F8BF.PDF) |
| `dpdpa_2023.pdf` | Digital Personal Data Protection Act, 2023 | Gazette 11 Aug 2023 (21 pp.) | [MeitY](https://www.meity.gov.in/static/uploads/2024/06/2bf1f0e9f04e6fb4f8fef35e82c42aa5.pdf) |

- **Target:** Question answering with verifiable PDF source passages (retrieval benchmark: exact-phrase hit in top-5 chunks).
- **License:** Public Indian government/regulatory documents (downloaded 30 Nov 2026). Check each publisher's terms before redistribution.

## Data transformations

- **Extraction & cleaning** (`scripts/ingest_docs.py`): PyMuPDF text layer only; strips running gazette headers and small-font amendment footnotes (`< 0.92×` body size).
- **Chunking:** Cross-page clause- and heading-aware chunks prefixed with `[Doc | Chapter | Regulation Heading]`, 720-char target budget, 110-char overlap trimmed to whole words via `_word_safe_tail()`.
- **Indexing:** Dense embeddings via `fastembed` (`all-MiniLM-L6-v2`, 384-dim) in Qdrant (`sebi_rbi_docs`, cloud or local `./qdrant_data`), plus in-memory `BM25Okapi` (custom English stop-word filter, no stemming) built at startup.
- **Eval split & leakage checks:** Dev set `RC-01..11` (tuned on — regression check only), Held-out 1 `HO-1..6` (partly used for diagnosis), Held-out 2 `HO-7..12` (used to reject the 200-char overlap; no longer clean), Held-out 3 `HO-13..32` (agent-written from PDF text without running the retriever, committed before eval, run once — not truly blind, may share wording with the source).

## Data limitations

- **Corpus breadth:** Only 5 statutory PDFs; excludes SEBI Master Circulars, PIT, and AIF regulations.
- **Outdated draft:** `rbi_model_risk_guidance_draft_2026.pdf` is the June 2026 draft; final RBI MRM guidance (3 Dec 2026) is not yet ingested.
- **Text-only extraction:** PyMuPDF misses table structure in financial schedules and leaves minor footnote fragments (10 in ICDR, 4 in LODR); `page` is the PDF page index, not the printed page number.
- **Tiny eval sets:** 11 dev, 12 held-out, and 10 generation questions (one miss moves Recall@5 by 8–9 points; no CIs).

## Approach

- **Baseline:** Pre-rechunk flat chunking and dense-only retrieval.
- **Final pipeline:** LangGraph supervisor routing between `rag_agent` (hybrid fusion: `0.60 × Dense + 0.40 × BM25_norm`, top-5, relevance floor `dense >= 0.40`) and `quant_agent` (calls Volatility Intelligence Platform REST API). LLM: Groq `openai/gpt-oss-120b` with fallback to `llama-3.3-70b-versatile` and then a 400-char extractive fallback.
- **Why chosen:** Hybrid fusion catches both paraphrased questions and exact statutory identifiers (e.g., `Regulation 38`), clause-aware chunking eliminates cross-page splits, and ONNX `fastembed` avoids loading PyTorch.

## System design and implementation

```mermaid
flowchart LR
    A[5 Regulatory PDFs] --> B[PyMuPDF & Clause Chunker<br/>scripts/ingest_docs.py]
    B --> C[Qdrant Dense + BM25<br/>backend/retriever.py]
    Q[User Query] --> R[LangGraph Supervisor<br/>backend/agents.py]
    R -->|compliance| C
    C -->|floor >= 0.40| L[Groq LLM + Sources]
    R -->|volatility| V[Volatility Platform API]
    V --> L
    L --> F[FastAPI :8000 → Next.js :3000]
```

| Layer | Stack |
| --- | --- |
| Retrieval & Orchestration | LangGraph, `qdrant-client`, `fastembed` (ONNX `all-MiniLM-L6-v2`), `rank-bm25`, PyMuPDF |
| LLM & Serving | Groq (`openai/gpt-oss-120b`), FastAPI, uvicorn, Docker |
| Frontend | Next.js 14, React 18, Tailwind CSS |
| Verification | pytest (22 offline hermetic tests), GitHub Actions CI (`scripts/render_readme.py --check`) |

## Repository layout

```text
sebi-rag-bot/
├── backend/       # FastAPI (main.py), LangGraph router/agents (agents.py), hybrid retriever (retriever.py)
├── frontend/      # Next.js 14 dark-mode chat UI
├── scripts/       # ingest_docs.py, eval_retrieval.py, eval_heldout.py, eval_rag.py, render_readme.py
├── data/          # 5 source regulatory PDFs
├── eval/          # retrieval_report.json, heldout1_clause.json, heldout2_clause.json, ragas_report.json, history/
└── tests/         # 22 offline pytest tests (conftest.py, test_retriever.py, test_agents.py, test_api.py)
```

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt -r requirements-dev.txt

# 2. Offline verification (no API key or Qdrant needed; matches CI)
python scripts/render_readme.py --check
python -m pytest -q

# 3. Configure & ingest locally (requires GROQ_API_KEY; QDRANT_* optional, defaults to ./qdrant_data)
cp .env.example .env
python scripts/ingest_docs.py

# 4. Run API & frontend (two terminals; or `docker compose up`)
uvicorn backend.main:app --reload --port 8000
cd frontend && npm install && npm run dev
```

**Expected output:** `render_readme.py --check` prints `PASS: sebi-rag-bot README.md matches saved eval/*.json artifacts.` and `pytest -q` passes **22 tests in ~0.6s**.

## Results and findings

<!-- EVAL_RESULTS:START -->
### Retrieval quality (`scripts/eval_retrieval.py`, `scripts/eval_heldout.py`)

Hit = a top-5 chunk from the expected PDF contains the target statutory phrase. Every row below comes from one saved run on the clause- and heading-aware corpus (**4489 chunks**, SHA-256 `8706be4a5d`):

| Question set | n | Recall@5 | MRR | Status of the set | Saved run |
|---|:---:|:---:|:---:|---|---|
| Dev set RC-01..11 | 11 | 9/11 (0.8182) | 0.6818 | tuned on: regression check only | `eval/retrieval_report.json` |
| Held-out 1, HO-1..6 | 6 | 5/6 (0.8333) | 0.5417 | partly used for diagnosis | `eval/heldout1_clause.json` |
| Held-out 2, HO-7..12 | 6 | 5/6 (0.8333) | 0.7000 | used to reject 200-char overlap; no longer clean | `eval/heldout2_clause.json` |
| **Held-out 3, HO-13..32** | 20 | **19/20 (0.9500)** | **0.8083** | **agent-written, run once (committed `7436a45`, SHA-256 `45ae9565bd`)** | `eval/heldout3_clause.json` |

Held-out 3 (`eval/heldout3_questions.txt`) was written from the PDF text by an agent without running the retriever and committed before a single evaluation run. Because the questions were derived from the PDF text, they may share wording with the source passages (19/20 is well above the earlier 10/12). No retrieval changes were made afterwards. Remaining misses at k=5: RC-02, RC-03, HO-6, HO-11, HO-32.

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
| Agent-written Held-out 3 (run once) Recall@5 is 19/20 (0.9500) with MRR 0.8083 | `eval/heldout3_clause.json` | Committed before eval (`7436a45`), may share wording with source PDFs; Held-out 2 is no longer clean (used for overlap decision) |
| LODR Reg 17 / 62D board-composition clause is never truncated mid-sentence (`>=50%` non-executive preserved) | `tests/test_retriever.py`, `tests/test_agents.py` | Saved `eval/ragas_report.json` is from the pre-rechunk Groq run; refresh requires live Groq API access |
| `/health` reports Qdrant readiness (`qdrant_ok`, `chunks_loaded`) and degrades cleanly when empty | `backend/main.py`, `tests/test_api.py` | Local `./qdrant_data` supports single-process lock; multi-worker deploys use Qdrant Cloud |
| 22/22 unit & API tests run 100% offline with 0 skips and no HuggingFace/Groq network calls | `tests/conftest.py`, `.github/workflows/ci.yml` | Deterministic projection embedder used in offline unit tests |
<!-- EVAL_RESULTS:END -->

**What didn't work:**
- **Larger chunk overlap (64 → 200 chars):** helped the dev set but hurt Held-out 2 (`5/6 → 3/6`); reverted (`eval/history/dev_overlap200.json`), which also means Held-out 2 is no longer a clean held-out set.
- **First relevance floor (fused score 0.35):** let 11 of 12 off-topic queries through; switched to top dense cosine `>= 0.40`.
- **Single-retriever fusion bug:** candidates found by only one retriever originally scored 0 on the other signal; fixing it lifted dev Recall@5 from `8/11` to `9/11` (`eval/history/dev_pre_fusion.json`, `dev_post_fusion.json`).
- **Remaining misses & stale LLM judge:** `RC-02`, `RC-03`, `HO-6`, and `HO-11` still miss at `k=5`; generation metrics remain below target and pre-rechunk.

### API endpoints (`backend/main.py`)
`GET /` (metadata) · `GET /health` (`qdrant_ok`, `chunks_loaded`, degraded mode) · `POST /query` (`{"question": "..."}`) · `GET /eval-summary` (serves `eval/ragas_report.json`).

## Project limitations

- **Self-judged generation eval:** The same LLM (`openai/gpt-oss-120b`) answers and judges, with unseeded sampling and no citation verification.
- **Shallow relevance floor:** Near-domain out-of-scope queries (e.g., RBI repo rate, SEBI chairman salary) can still pass `dense >= 0.40`.
- **No BM25 stemming:** Inflected forms ("allotted" vs "allotment") do not match in the sparse signal.
- **Single-turn only & live dependencies:** No multi-turn memory; full Q&A requires a live `GROQ_API_KEY` and Qdrant Cloud (local `./qdrant_data` holds a single-process lock).

## Possible upgrades

1. **Re-ingest final RBI MRM guidance (3 Dec 2026)** and re-run `scripts/eval_rag.py` on the 4,489-chunk index to refresh generation metrics and restore the live demo.
2. **Two-stage cross-encoder reranking** (`bge-reranker-large`) over top-20 hybrid candidates to improve `k=5` precision and MRR.
3. **Table-aware PDF extraction** (Camelot / Table Transformer) for financial ratio schedules and disclosure matrices.
4. **BM25 stemming + larger held-out eval set** (50+ questions with bootstrap CIs) and an independent judge model.
5. **Citation verification & multi-turn memory** checking quoted regulation numbers against retrieved chunk metadata, backed by Redis session state.

## License

[MIT License](LICENSE). Educational research and compliance decision-support project; not legal counsel or statutory advice.
