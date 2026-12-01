"""Evaluation script for Hybrid Retriever.
Computes Recall@K and MRR across regulatory benchmark test cases.
Saves results to eval/retrieval_report.json.
"""
import os
import sys
import json
import hashlib
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import List, Dict, Any

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.retriever import HybridRetriever

TEST_CASES = [
    {
        "id": "RC-01",
        "query": "What acquisition makes an open offer mandatory under the SAST regulations?",
        "expected_source": "sebi_sast_regulations.pdf",
        "target_keywords": ["unless the acquirer makes a public announcement of an open offer"]
    },
    {
        "id": "RC-02",
        "query": "How large must an open offer be, as a share of the target company?",
        "expected_source": "sebi_sast_regulations.pdf",
        "target_keywords": ["at least twenty six per cent"]
    },
    {
        "id": "RC-03",
        "query": "How much money must an acquirer put in escrow before an open offer?",
        "expected_source": "sebi_sast_regulations.pdf",
        "target_keywords": ["on the first five hundred crore", "additional amount equal to ten per cent"]
    },
    {
        "id": "RC-04",
        "query": "What share of a listed company's board must be non-executive, and how many must be independent when the chairperson is non-executive?",
        "expected_source": "sebi_lodr_2015.pdf",
        "target_keywords": ["not less than fifty per cent", "one-third of the board"]
    },
    {
        "id": "RC-05",
        "query": "Within how many hours must a listed entity disclose a Schedule III Part A event?",
        "expected_source": "sebi_lodr_2015.pdf",
        "target_keywords": ["twenty four hours from the occurrence"]
    },
    {
        "id": "RC-06",
        "query": "What net tangible assets must an issuer have to be eligible for an IPO?",
        "expected_source": "sebi_icdr_2018.pdf",
        "target_keywords": ["three crore rupees"]
    },
    {
        "id": "RC-07",
        "query": "How long are shares allotted to anchor investors locked in?",
        "expected_source": "sebi_icdr_2018.pdf",
        "target_keywords": ["lock-in of 90 days", "lock-in of 30 days"]
    },
    {
        "id": "RC-08",
        "query": "Who must a data fiduciary inform when a personal data breach happens?",
        "expected_source": "dpdpa_2023.pdf",
        "target_keywords": ["each affected data principal"]
    },
    {
        "id": "RC-09",
        "query": "What is the maximum penalty if a data fiduciary fails to keep reasonable security safeguards?",
        "expected_source": "dpdpa_2023.pdf",
        "target_keywords": ["crore"]
    },
    {
        "id": "RC-10",
        "query": "Must third-party models be independently validated by a regulated entity under the RBI draft?",
        "expected_source": "rbi_model_risk_guidance_draft_2026.pdf",
        "target_keywords": ["independent validation"]
    },
    {
        "id": "RC-11",
        "query": "How does the RBI draft expect models to be tiered by risk?",
        "expected_source": "rbi_model_risk_guidance_draft_2026.pdf",
        "target_keywords": ["tiering"]
    }
]


def evaluate_retrieval(k: int = 5) -> Dict[str, Any]:
    print(f"Initializing HybridRetriever for Recall@{k} and MRR evaluation...")
    retriever = HybridRetriever()

    results_detail = []
    hits_at_k = 0
    reciprocal_ranks = []

    print("-" * 75)
    print(f"{'ID':<6} | {'Query':<45} | {'Hit?':<5} | {'Rank':<5} | {'Top Source':<20}")
    print("-" * 75)

    for case in TEST_CASES:
        cid = case["id"]
        query = case["query"]
        expected_src = case["expected_source"].lower()
        keywords = [kw.lower() for kw in case["target_keywords"]]

        retrieved = retriever.retrieve(query, k=k)

        first_hit_rank = None
        for rank_idx, item in enumerate(retrieved, start=1):
            text_lower = " ".join(item.get("text", "").lower().split())  # whitespace-normalised
            item_src = item.get("source", "").lower()

            # A hit matches the source document and at least one target keyword
            has_keyword = any(kw in text_lower for kw in keywords)
            source_matches = expected_src in item_src

            if has_keyword and source_matches:
                first_hit_rank = rank_idx
                break

        if first_hit_rank is not None and first_hit_rank <= k:
            hits_at_k += 1
            rr = 1.0 / first_hit_rank
            reciprocal_ranks.append(rr)
            hit_str = "YES"
            rank_str = str(first_hit_rank)
        else:
            reciprocal_ranks.append(0.0)
            hit_str = "NO"
            rank_str = "N/A"

        top_src = retrieved[0].get("source", "none") if retrieved else "none"
        short_query = query[:42] + "..." if len(query) > 45 else query
        print(f"{cid:<6} | {short_query:<45} | {hit_str:<5} | {rank_str:<5} | {top_src:<20}")

        results_detail.append({
            "id": cid,
            "query": query,
            "hit": hit_str == "YES",
            "rank": first_hit_rank,
            "expected_source": case["expected_source"],
            "top_retrieved": [
                {"source": r.get("source"), "score": r.get("rerank_score"), "snippet": r.get("text")[:100]}
                for r in retrieved[:3]
            ]
        })

    recall_at_k = hits_at_k / len(TEST_CASES)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    print("-" * 75)
    print(f"Total Test Cases : {len(TEST_CASES)}")
    print(f"Recall@{k}         : {recall_at_k:.4f} ({hits_at_k}/{len(TEST_CASES)})")
    print(f"MRR (Mean RR)    : {mrr:.4f}")
    print("-" * 75)

    eval_dir = Path("eval")
    eval_dir.mkdir(exist_ok=True)
    def _ver(pkg):
        try:
            return metadata.version(pkg)
        except Exception:
            return None

    corpus_texts = sorted(c.get("text", "") for c in retriever.chunks)
    run_info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: _ver(p) for p in ("fastembed", "rank-bm25", "qdrant-client", "numpy")},
        "embedding_model": retriever.model_name,
        "dense_active": retriever.encode_text("probe") is not None,
        "fusion": "0.60*dense + 0.40*bm25/max_bm25",
        "n_chunks": len(retriever.chunks),
        "corpus_sha256": hashlib.sha256("\n".join(corpus_texts).encode("utf-8")).hexdigest(),
        "corpus_note": "REAL official texts: SEBI LODR (amended to Jan 22 2026), SEBI SAST (Dec 5 2025), SEBI ICDR (Dec 5 2025), DPDP Act 2023, RBI draft model-risk guidance (June 2026 draft, not final). Amendment footnotes stripped by font size; a dry run found residual footnote fragments: 10 (w.e.f.) in ICDR, 3 (w.e.f.) and 1 (Inserted by) in LODR.",
        "seed": "none (deterministic: no sampling, no training)",
    }
    report_data = {
        "metric": f"Recall@{k} & MRR",
        "num_test_cases": len(TEST_CASES),
        "recall_at_k": round(recall_at_k, 4),
        "mrr": round(mrr, 4),
        "k": k,
        "run": run_info,
        "details": results_detail
    }

    report_path = eval_dir / "retrieval_report.json"
    report_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    print(f"Saved retrieval evaluation report to {report_path}")

    return report_data

if __name__ == "__main__":
    evaluate_retrieval()
