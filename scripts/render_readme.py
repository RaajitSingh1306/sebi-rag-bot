"""Regenerate and check SEBI RAG Bot README evaluation block from eval/*.json.

Usage:
    python scripts/render_readme.py          # update README.md from saved eval/*.json
    python scripts/render_readme.py --check  # exit 1 if README.md differs from eval/*.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
START = "<!-- EVAL_RESULTS:START -->"
END = "<!-- EVAL_RESULTS:END -->"


def load_json(name: str) -> dict:
    """Load a JSON evaluation artifact from eval/."""
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def build_block() -> tuple[str, dict]:
    """Render the README EVAL_RESULTS markdown block and return summary metadata."""
    dev = load_json("retrieval_report.json")
    ho1 = load_json("heldout1_clause.json")
    ho2 = load_json("heldout2_clause.json")
    rag = load_json("ragas_report.json")

    n_chunks = dev["run"]["n_chunks"]
    sha = dev["run"]["corpus_sha256"]
    dev_hits = sum(1 for detail in dev["details"] if detail["hit"])
    ho1_hits = sum(1 for detail in ho1["details"] if detail["hit"])
    ho2_hits = sum(1 for detail in ho2["details"] if detail["hit"])
    ho_tot_hits = ho1_hits + ho2_hits
    ho_tot_n = ho1["n_cases"] + ho2["n_cases"]
    ho_mean_mrr = round((ho1["mrr"] + ho2["mrr"]) / 2.0, 4)

    misses_dev = [detail["id"] for detail in dev["details"] if not detail["hit"]]
    misses_ho = [detail["id"] for detail in ho1["details"] if not detail["hit"]] + [detail["id"] for detail in ho2["details"] if not detail["hit"]]

    lines = [
        "### Retrieval quality (`scripts/eval_retrieval.py`, `scripts/eval_heldout.py`)",
        "",
        f"Hit = a top-5 chunk from the expected PDF contains the target statutory phrase. Every row below comes from one saved run on the clause- and heading-aware corpus (**{n_chunks} chunks**, SHA-256 `{sha[:10]}`):",
        "",
        "| Question set | n | Recall@5 | MRR | Status of the set | Saved run |",
        "|---|:---:|:---:|:---:|---|---|",
        f"| Dev set RC-01..11 | {dev['num_test_cases']} | {dev_hits}/{dev['num_test_cases']} ({dev['recall_at_k']:.4f}) | {dev['mrr']:.4f} | tuned on: regression check only | `eval/retrieval_report.json` |",
        f"| Held-out 1, HO-1..6 | {ho1['n_cases']} | {ho1_hits}/{ho1['n_cases']} ({ho1['recall_at_k']:.4f}) | {ho1['mrr']:.4f} | partly used for diagnosis | `eval/heldout1_clause.json` |",
        f"| Held-out 2, HO-7..12 | {ho2['n_cases']} | {ho2_hits}/{ho2['n_cases']} ({ho2['recall_at_k']:.4f}) | {ho2['mrr']:.4f} | clean held-out benchmark | `eval/heldout2_clause.json` |",
        f"| **Held-out 1+2** | {ho_tot_n} | **{ho_tot_hits}/{ho_tot_n}** | **{ho_mean_mrr:.4f}** (mean of the two runs) | headline retrieval benchmark | `eval/heldout1_clause.json`, `eval/heldout2_clause.json` |",
        "",
        f"Cross-page clause/heading-aware chunking (`[Doc | Chapter | Regulation Heading]` prefix, 720-char clause budget, 110-char word-safe overlap) resolved the prior `RC-01` cross-page split (now Rank 1) and the `RAG-04` / `RC-04` LODR Reg 17/62D mid-clause truncation (now Rank 1), lifting combined Held-out MRR from `0.4319` to `{ho_mean_mrr:.4f}`. Remaining misses at k=5: {', '.join(misses_dev + misses_ho)}.",
        "",
        "### Generation quality (custom LLM judge; `scripts/eval_rag.py`)",
        "",
        f"Saved Groq LLM-judge run (`eval/ragas_report.json`, `{rag['answer_model']}`, `{rag['run']['timestamp_utc']}`, `{rag['run']['n_chunks']}`-chunk pre-rechunk baseline; requires live `GROQ_API_KEY` network access via `python scripts/eval_rag.py` to refresh):",
        "",
        "| Metric | Saved score | Target | Note |",
        "|---|:---:|:---:|---|",
        f"| **Faithfulness** | **{rag['faithfulness']:.3f}** | > 0.85 | Pre-rechunk run (`RAG-01`/`RAG-02` retrieval misses scored 0.0) |",
        f"| **Answer Relevancy** | **{rag['answer_relevancy']:.3f}** | > 0.80 | `RAG-04` truncation fixed & covered by `test_rag04_lodr_board_composition_chunking_and_retrieval` |",
        f"| **Context Recall** | **{rag['context_recall']:.3f}** | > 0.85 | Self-judged 0-1 ratings (`n = {rag['num_test_cases']}`) |",
        "",
        "### Claim Table",
        "",
        "| Claim | Evidence file | Caveat |",
        "|---|---|---|",
        f"| Clause/heading-aware ingestion produces {n_chunks} chunks across 5 official Indian regulatory PDFs (829 pages) | `scripts/ingest_docs.py`, `eval/retrieval_report.json` | RBI text is the June 2026 draft MRM guidance; plain-text PyMuPDF layer |",
        f"| Held-out Recall@5 is {ho_tot_hits}/{ho_tot_n} with mean MRR {ho_mean_mrr:.4f} (clean Held-out 2 MRR {ho2['mrr']:.4f}) | `eval/heldout1_clause.json`, `eval/heldout2_clause.json` | Small evaluation sets (12 held-out, 11 dev); exact-phrase hit definition |",
        "| LODR Reg 17 / 62D board-composition clause is never truncated mid-sentence (`>=50%` non-executive preserved) | `tests/test_retriever.py`, `tests/test_agents.py` | Saved `eval/ragas_report.json` is from the pre-rechunk Groq run; refresh requires live Groq API access |",
        "| `/health` reports Qdrant readiness (`qdrant_ok`, `chunks_loaded`) and degrades cleanly when empty | `backend/main.py`, `tests/test_api.py` | Local `./qdrant_data` supports single-process lock; multi-worker deploys use Qdrant Cloud |",
        "| 22/22 unit & API tests run 100% offline with 0 skips and no HuggingFace/Groq network calls | `tests/conftest.py`, `.github/workflows/ci.yml` | Deterministic projection embedder used in offline unit tests |",
    ]
    meta = {"n_chunks": n_chunks, "sha": sha, "ho_tot_hits": ho_tot_hits, "ho_tot_n": ho_tot_n}
    return "\n".join(lines) + "\n", meta


def main() -> int:
    """Update README.md between EVAL_RESULTS markers, or check sync with --check."""
    block, meta = build_block()
    readme_path = ROOT / "README.md"
    raw = readme_path.read_text(encoding="utf-8")
    if START not in raw or END not in raw:
        print("ERROR: README.md missing EVAL_RESULTS markers.")
        return 1
    head, rest = raw.split(START, 1)
    tail = rest.split(END, 1)[1]
    expected = head + START + "\n" + block + END + tail
    if "--check" in sys.argv:
        if raw != expected:
            print("FAIL: README.md out of sync with eval/*.json. Run `python scripts/render_readme.py`.")
            return 1
        print("PASS: sebi-rag-bot README.md matches saved eval/*.json artifacts.")
        return 0
    readme_path.write_text(expected, encoding="utf-8", newline="\n")
    print(f"Updated README.md ({meta['n_chunks']} chunks, SHA {meta['sha'][:10]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
