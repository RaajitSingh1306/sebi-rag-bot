"""LLM-as-judge evaluation for SEBI RAG Bot (custom prompts; the ragas library is NOT used).
Runs 10 benchmark Q&A pairs through the multi-agent pipeline and computes:
- Faithfulness
- Answer Relevancy
- Context Recall
using the Groq model set in GROQ_MODEL (default openai/gpt-oss-120b) as the judge.
Judge failures are recorded as None and counted, never replaced by a default score.
Saves results to eval/ragas_report.json.
"""
import os
import re
import sys
import json
import time
import hashlib
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

# Ensure project root is in sys.path and stdout handles unicode
sys.path.insert(0, str(Path(__file__).parent.parent))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# (removed: unused ragas/vertexai import workaround; the ragas library is not used here)

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from backend.agents import build_graph, get_retriever

TEST_DATASET = [
    {
        "id": "RAG-01",
        "question": "What acquisition makes an open offer mandatory under the SEBI SAST Regulations?",
        "ground_truth": "No acquirer may acquire shares or voting rights in a target company which, taken together with existing holdings, entitle them to exercise 25 per cent or more of the voting rights, unless the acquirer makes a public announcement of an open offer (Regulation 3(1))."
    },
    {
        "id": "RAG-02",
        "question": "How large must an open offer be under the SAST Regulations?",
        "ground_truth": "The open offer must be for at least 26 per cent of total shares of the target company, as of the tenth working day from the closure of the tendering period (Regulation 7(1))."
    },
    {
        "id": "RAG-03",
        "question": "How much must an acquirer deposit in escrow for an open offer, and by when?",
        "ground_truth": "Not later than two working days before the detailed public statement: 25 per cent of the consideration on the first five hundred crore rupees, plus an additional 10 per cent of the balance consideration (Regulation 17(1))."
    },
    {
        "id": "RAG-04",
        "question": "Under SEBI LODR, what share of the board must be non-executive directors, and how many independent directors are needed when the chairperson is non-executive?",
        "ground_truth": "Not less than fifty per cent of the board must be non-executive directors. Where the chairperson is a non-executive director, at least one-third of the board must be independent directors; where there is no regular non-executive chairperson, at least half (Regulation 17(1))."
    },
    {
        "id": "RAG-05",
        "question": "Within what time must a listed entity disclose a Part A Schedule III event under SEBI LODR?",
        "ground_truth": "As soon as reasonably possible and not later than twenty four hours from the occurrence of the event or information, with an explanation for the delay if disclosed later (Regulation 30(6))."
    },
    {
        "id": "RAG-06",
        "question": "What net tangible assets must an issuer have to make an IPO under SEBI ICDR?",
        "ground_truth": "Net tangible assets of at least three crore rupees, calculated on a restated and consolidated basis, in each of the preceding three full years, of which not more than fifty per cent are held in monetary assets (Regulation 6(1)(a))."
    },
    {
        "id": "RAG-07",
        "question": "What lock-in applies to shares allotted to anchor investors under SEBI ICDR?",
        "ground_truth": "A lock-in of 90 days on fifty per cent of the shares allotted to anchor investors and 30 days on the remaining fifty per cent, each from the date of allotment."
    },
    {
        "id": "RAG-08",
        "question": "Who must a data fiduciary notify of a personal data breach under the DPDP Act 2023?",
        "ground_truth": "The data fiduciary must give the Data Protection Board and each affected Data Principal intimation of the breach in the prescribed form and manner (Section 8(6))."
    },
    {
        "id": "RAG-09",
        "question": "What is the maximum penalty under the DPDP Act 2023 for failing to take reasonable security safeguards to prevent a personal data breach?",
        "ground_truth": "The penalty may extend to two hundred and fifty crore rupees (Schedule, breach of the obligation under Section 8(5))."
    },
    {
        "id": "RAG-10",
        "question": "Does the RBI draft guidance require independent validation of third-party models?",
        "ground_truth": "Yes. All models, including third-party models, must be subject to independent validation by the regulated entity (paragraph 29), notwithstanding any validation or assurance from the third-party provider (paragraph 46). This is a June 2026 draft, not final."
    }
]


def _format_score(score):
    """Format a metric score to two decimal places or return FAILED for None."""
    return "FAILED" if score is None else f"{score:.2f}"

def _judge(llm, prompt, tries=4):
    """Call the judge with backoff; raise the last error if every try fails."""
    last_error = None
    for attempt in range(tries):
        try:
            return llm.invoke([HumanMessage(content=prompt)]).content.strip()
        except Exception as error:
            last_error = error
            time.sleep(5 * (attempt + 1))
    raise last_error

def run_evaluation():
    """Evaluate faithfulness, answer relevancy, and context recall via LLM judge."""
    print("=" * 80)
    print("SEBI RAG Bot — LLM-as-judge Evaluation Pipeline (judge = GROQ_MODEL)")
    print("=" * 80)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key.startswith("gsk_your_"):
        print("ERROR: Valid GROQ_API_KEY required in .env for evaluation.")
        return

    graph = build_graph()
    if len(get_retriever().chunks) == 0:
        print("ERROR: retriever loaded 0 chunks (missing Qdrant collection? check QDRANT_URL in .env). No report written.")
        return
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    judge_llm = ChatGroq(model=model_name, api_key=api_key, temperature=0.0)

    results = []
    faithfulness_scores = []
    relevancy_scores = []
    recall_scores = []

    print(f"Running pipeline on {len(TEST_DATASET)} benchmark questions...\n")

    for index, item in enumerate(TEST_DATASET, start=1):
        question = item["question"]
        ground_truth = item["ground_truth"]
        print(f"[{index}/{len(TEST_DATASET)}] Query: {question}")

        # 1. Execute agent graph
        response = graph.invoke({
            "messages": [HumanMessage(content=question)],
            "next_agent": "",
            "sources": []
        })
        generated_answer = response["messages"][-1].content
        retrieved_sources = response.get("sources", [])
        contexts = [source.get("text", "") for source in retrieved_sources]

        # Rate limiting pause between Groq calls (~30 req/min free tier)
        time.sleep(1.0)

        # 2. Compute Faithfulness via LLM Judge:
        # Are the claims in the generated answer inferable from the retrieved context?
        faithfulness_prompt = (
            "You are an expert evaluator. Evaluate FAITHFULNESS.\n"
            f"CONTEXT:\n{' '.join(contexts)}\n\n"
            f"ANSWER:\n{generated_answer}\n\n"
            "Question: Is every factual claim in the ANSWER inferable directly from the CONTEXT without external assumptions?\n"
            "Rate FAITHFULNESS between 0.0 and 1.0 (1.0 = completely grounded, 0.0 = completely hallucinated).\n"
            "Output ONLY a single floating point number like '0.95' or '1.0' and nothing else."
        )
        try:
            faithfulness_response = _judge(judge_llm, faithfulness_prompt)
            faithfulness_match = re.search(r"(\d+\.?\d*)", faithfulness_response)
            faithfulness_score = min(1.0, max(0.0, float(faithfulness_match.group(1)))) if faithfulness_match else None
        except Exception as error:
            print(f"  Warning evaluating faithfulness: {error}")
            faithfulness_score = None
        faithfulness_scores.append(faithfulness_score)

        time.sleep(1.0)

        # 3. Compute Answer Relevancy via LLM Judge:
        # Does the generated answer directly address the user's question?
        relevancy_prompt = (
            "You are an expert evaluator. Evaluate ANSWER RELEVANCY.\n"
            f"QUESTION:\n{question}\n\n"
            f"ANSWER:\n{generated_answer}\n\n"
            "Question: Does the answer directly, accurately, and completely answer the specific question asked?\n"
            "Rate ANSWER RELEVANCY between 0.0 and 1.0 (1.0 = directly relevant and helpful, 0.0 = completely irrelevant).\n"
            "Output ONLY a single floating point number like '0.95' or '1.0' and nothing else."
        )
        try:
            relevancy_response = _judge(judge_llm, relevancy_prompt)
            relevancy_match = re.search(r"(\d+\.?\d*)", relevancy_response)
            relevancy_score = min(1.0, max(0.0, float(relevancy_match.group(1)))) if relevancy_match else None
        except Exception as error:
            print(f"  Warning evaluating relevancy: {error}")
            relevancy_score = None
        relevancy_scores.append(relevancy_score)

        time.sleep(1.0)

        # 4. Compute Context Recall:
        # Does the retrieved context contain the ground truth facts?
        recall_prompt = (
            "You are an expert evaluator. Evaluate CONTEXT RECALL.\n"
            f"RETRIEVED CONTEXT:\n{' '.join(contexts)}\n\n"
            f"GROUND TRUTH:\n{ground_truth}\n\n"
            "Question: Are the key factual requirements from the GROUND TRUTH present in the RETRIEVED CONTEXT?\n"
            "Rate CONTEXT RECALL between 0.0 and 1.0 (1.0 = fully present, 0.0 = not retrieved at all).\n"
            "Output ONLY a single floating point number like '1.0' and nothing else."
        )
        try:
            recall_response = _judge(judge_llm, recall_prompt)
            recall_match = re.search(r"(\d+\.?\d*)", recall_response)
            recall_score = min(1.0, max(0.0, float(recall_match.group(1)))) if recall_match else None
        except Exception as error:
            print(f"  Warning evaluating context recall: {error}")
            recall_score = None
        recall_scores.append(recall_score)

        print(f"  -> Faithfulness: {_format_score(faithfulness_score)} | Relevancy: {_format_score(relevancy_score)} | Recall: {_format_score(recall_score)}\n")

        results.append({
            "id": item["id"],
            "question": question,
            "ground_truth": ground_truth,
            "generated_answer": generated_answer,
            "faithfulness": None if faithfulness_score is None else round(faithfulness_score, 4),
            "answer_relevancy": None if relevancy_score is None else round(relevancy_score, 4),
            "context_recall": None if recall_score is None else round(recall_score, 4),
            "answer_is_fallback": generated_answer.startswith("[Grounded Regulatory Extract]"),
            "sources": [source.get("source") for source in retrieved_sources]
        })

    def _avg(scores):
        valid_scores = [score for score in scores if score is not None]
        return (sum(valid_scores) / len(valid_scores)) if valid_scores else None

    n_failed = {
        "faithfulness": sum(score is None for score in faithfulness_scores),
        "answer_relevancy": sum(score is None for score in relevancy_scores),
        "context_recall": sum(score is None for score in recall_scores),
    }
    avg_faithfulness = _avg(faithfulness_scores)
    avg_relevancy = _avg(relevancy_scores)
    avg_recall = _avg(recall_scores)

    print("=" * 80)
    print("FINAL EVALUATION METRICS REPORT")
    print("=" * 80)
    def _format_metric_line(name, avg, target, failed):
        if avg is None:
            return f"{name:<17}: n/a (all {failed} judge calls failed)"
        verdict = "PASSED" if avg > target else "FAIL"
        return f"{name:<17}: {avg:.4f} (Target: > {target}) -> {verdict} | judge calls failed: {failed}/{len(TEST_DATASET)}"

    print(_format_metric_line("Faithfulness", avg_faithfulness, 0.85, n_failed["faithfulness"]))
    print(_format_metric_line("Answer Relevancy", avg_relevancy, 0.80, n_failed["answer_relevancy"]))
    print(_format_metric_line("Context Recall", avg_recall, 0.85, n_failed["context_recall"]))
    print("=" * 80)

    def _get_version(package):
        try:
            return metadata.version(package)
        except Exception:
            return None

    def _round4(value):
        return None if value is None else round(value, 4)

    corpus_texts = sorted(chunk.get("text", "") for chunk in get_retriever().chunks)
    report_data = {
        "judge_model": model_name,
        "answer_model": model_name,
        "num_test_cases": len(TEST_DATASET),
        "faithfulness": _round4(avg_faithfulness),
        "answer_relevancy": _round4(avg_relevancy),
        "context_recall": _round4(avg_recall),
        "judge_calls_failed": n_failed,
        "answers_from_extract_fallback": sum(1 for result in results if result["answer_is_fallback"]),
        "answers_with_no_sources": sum(1 for result in results if not result["sources"]),
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {package: _get_version(package) for package in ("langchain-groq", "langgraph", "fastembed", "qdrant-client", "rank-bm25")},
            "n_chunks": len(corpus_texts),
            "qdrant_mode": "cloud" if (os.getenv("QDRANT_URL") and os.getenv("QDRANT_API_KEY")) else "local ./qdrant_data",
            "corpus_sha256": hashlib.sha256("\n".join(corpus_texts).encode("utf-8")).hexdigest(),
            "corpus_note": "REAL official texts: SEBI LODR (amended to Jan 22 2026), SEBI SAST (Dec 5 2025), SEBI ICDR (Dec 5 2025), DPDP Act 2023, RBI draft model-risk guidance (June 2026 draft, not final). Amendment footnotes stripped by font size; a dry run found residual footnote fragments: 10 (w.e.f.) in ICDR, 3 (w.e.f.) and 1 (Inserted by) in LODR.",
            "seed": "none: LLM sampling is not seeded (answer temperature 0.1, judge 0.0); a rerun can differ",
        },
        "details": results,
        "note": "Custom LLM-as-judge prompts, not the ragas library. The same model answers and judges (self-judging bias). 10 hand-written questions written before the first retrieval run on this corpus and not edited since (later used to diagnose retrieval bugs, so they are a dev set); ground truths are clauses quoted from the official texts, checked by text search. Scores are 0-1 model ratings, not statistical estimates."
    }

    eval_dir = Path("eval")
    eval_dir.mkdir(exist_ok=True)
    report_file = eval_dir / "ragas_report.json"
    report_file.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {report_file}")

if __name__ == "__main__":
    run_evaluation()
