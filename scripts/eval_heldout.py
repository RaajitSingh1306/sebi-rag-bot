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
norm = lambda s: " ".join(s.lower().split())


def load_cases():
    raw = CASES_FILE.read_bytes()
    try:
        txt = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        txt = raw.decode("cp1252")
    cases = []
    for line in txt.splitlines():
        if not line.strip():
            continue
        p = [x.strip() for x in line.split("|")]
        if len(p) != 4:
            raise SystemExit("BAD LINE (need 4 fields): " + line[:60])
        cases.append({"id": p[0], "query": p[1], "expected_source": p[2], "target": norm(p[3])})
    return cases


def ver(pkg):
    try:
        return metadata.version(pkg)
    except Exception:
        return None


def sha(path):
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def is_hit(case, item):
    return case["target"] in norm(item["text"]) and case["expected_source"].lower() in item["source"].lower()


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval/heldout_report.json")
    if out.exists():
        raise SystemExit(f"{out} already exists; rename it or pass another output path. Nothing written.")
    cases = load_cases()
    r = HybridRetriever()
    if not r.chunks:
        raise SystemExit("ERROR: retriever loaded 0 chunks (check QDRANT_URL in .env). No report written.")
    details = []
    for c in cases:
        n_targets = sum(1 for ch in r.chunks if is_hit(c, ch))
        res = r.retrieve(c["query"], k=K)
        rank = next((n for n, t in enumerate(res, 1) if is_hit(c, t)), None)
        details.append({
            "id": c["id"], "query": c["query"], "expected_source": c["expected_source"],
            "target_phrase": c["target"], "n_target_chunks_in_corpus": n_targets,
            "hit": rank is not None, "rank": rank,
            "top_retrieved": [{"source": t["source"], "score": round(float(t["rerank_score"]), 4),
                               "snippet": norm(t["text"])[:80]} for t in res],
        })
    recall = sum(d["hit"] for d in details) / len(details)
    mrr = sum(1.0 / d["rank"] for d in details if d["rank"]) / len(details)
    texts = sorted(ch.get("text", "") for ch in r.chunks)
    report = {
        "metric": f"Recall@{K} & MRR on a HELD-OUT set (questions fixed before any held-out run)",
        "k": K, "n_cases": len(details), "recall_at_k": round(recall, 4), "mrr": round(mrr, 4),
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {p: ver(p) for p in ("fastembed", "rank-bm25", "qdrant-client", "numpy")},
            "dense_active": r.encode_text("probe") is not None,
            "n_chunks": len(r.chunks),
            "corpus_sha256": hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest(),
            "retriever_py_sha256": sha("backend/retriever.py"),
            "ingest_py_sha256": sha("scripts/ingest_docs.py"),
            "questions_file_sha256": sha(CASES_FILE),
            "seed": "none (deterministic: no sampling, no training)",
        },
        "details": details,
    }
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for d in details:
        print(f"{d['id']}  hit={'YES' if d['hit'] else 'NO ':3}  rank={d['rank']}  target_chunks={d['n_target_chunks_in_corpus']}")
    print(f"Recall@{K}: {recall:.4f} ({sum(d['hit'] for d in details)}/{len(details)})   MRR: {mrr:.4f}")
    print("Saved", out)


main()
