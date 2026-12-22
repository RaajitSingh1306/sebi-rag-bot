"""Held-out retrieval eval. Reads eval/heldout_questions.txt (id | question | source pdf | target phrase).
Usage: python scripts/eval_heldout.py [output.json]   (refuses to overwrite an existing report)"""
import os, sys
import json
import hashlib
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

sys.path.insert(0, ".")
from backend.retriever import HybridRetriever

K = 5
CASES_FILE = Path(os.environ.get("HELDOUT_QUESTIONS", "eval/heldout_questions.txt"))
def normalize_text(text: str) -> str:
    """Lowercase text and collapse consecutive whitespace to single spaces."""
    return " ".join(text.lower().split())


def load_cases():
    """Parse pipe-delimited held-out evaluation cases from CASES_FILE."""
    raw = CASES_FILE.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    cases = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 4:
            raise SystemExit("BAD LINE (need 4 fields): " + line[:60])
        cases.append({
            "id": parts[0],
            "query": parts[1],
            "expected_source": parts[2],
            "target": normalize_text(parts[3]),
        })
    return cases


def ver(package: str):
    """Return the installed version of a package, or None if unavailable."""
    try:
        return metadata.version(package)
    except Exception:
        return None


def sha(path):
    """Return the SHA-256 hex digest of a file, or None if it does not exist."""
    file_path = Path(path)
    return hashlib.sha256(file_path.read_bytes()).hexdigest() if file_path.exists() else None


def is_hit(case, item):
    """Return True when a retrieved item matches the case source and target phrase."""
    return case["target"] in normalize_text(item["text"]) and case["expected_source"].lower() in item["source"].lower()


def main():
    """Run held-out Recall@K and MRR evaluation and write a new JSON report."""
    output_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval/heldout_report.json")
    if output_path.exists():
        raise SystemExit(f"{output_path} already exists; rename it or pass another output path. Nothing written.")
    cases = load_cases()
    retriever = HybridRetriever()
    if not retriever.chunks:
        raise SystemExit("ERROR: retriever loaded 0 chunks (check QDRANT_URL in .env). No report written.")
    details = []
    for case in cases:
        n_targets = sum(1 for chunk in retriever.chunks if is_hit(case, chunk))
        results = retriever.retrieve(case["query"], k=K)
        rank = next((rank_num for rank_num, item in enumerate(results, 1) if is_hit(case, item)), None)
        details.append({
            "id": case["id"], "query": case["query"], "expected_source": case["expected_source"],
            "target_phrase": case["target"], "n_target_chunks_in_corpus": n_targets,
            "hit": rank is not None, "rank": rank,
            "top_retrieved": [{"source": item["source"], "score": round(float(item["rerank_score"]), 4),
                               "snippet": normalize_text(item["text"])[:80]} for item in results],
        })
    recall = sum(detail["hit"] for detail in details) / len(details)
    mrr = sum(1.0 / detail["rank"] for detail in details if detail["rank"]) / len(details)
    texts = sorted(chunk.get("text", "") for chunk in retriever.chunks)
    report = {
        "metric": f"Recall@{K} & MRR on a HELD-OUT set (questions fixed before any held-out run)",
        "k": K, "n_cases": len(details), "recall_at_k": round(recall, 4), "mrr": round(mrr, 4),
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {package: ver(package) for package in ("fastembed", "rank-bm25", "qdrant-client", "numpy")},
            "dense_active": retriever.encode_text("probe") is not None,
            "n_chunks": len(retriever.chunks),
            "corpus_sha256": hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest(),
            "retriever_py_sha256": sha("backend/retriever.py"),
            "ingest_py_sha256": sha("scripts/ingest_docs.py"),
            "questions_file_sha256": sha(CASES_FILE),
            "seed": "none (deterministic: no sampling, no training)",
        },
        "details": details,
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for detail in details:
        print(f"{detail['id']}  hit={'YES' if detail['hit'] else 'NO ':3}  rank={detail['rank']}  target_chunks={detail['n_target_chunks_in_corpus']}")
    print(f"Recall@{K}: {recall:.4f} ({sum(detail['hit'] for detail in details)}/{len(details)})   MRR: {mrr:.4f}")
    print("Saved", output_path)


main()
