"""LangGraph multi-agent system for SEBI RAG Bot.
Routes compliance/regulatory queries to rag_agent and market data queries to quant_agent.
Powered by Groq (Llama 3.3 70B versatile).
"""
import os
import operator
from typing import TypedDict, Annotated, List, Dict, Any, Optional
import httpx
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

from backend.retriever import HybridRetriever

load_dotenv()

# State definition
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    next_agent: str
    sources: List[Dict[str, Any]]

# Minimum hybrid rerank_score required before the top retrieved chunk is trusted enough
# to answer from. Tune via env var if you find it too strict/loose after testing.
# NOTE: this only catches genuinely POOR matches (low score). A query that shares
# vocabulary with an unrelated clause (e.g. both mention "SEBI") can still score high
# while not actually answering the question — this threshold will not catch that case.
RAG_RELEVANCE_THRESHOLD = float(os.getenv("RAG_RELEVANCE_THRESHOLD", "0.40"))  # gate on the top DENSE cosine of the 5 retrieved chunks; see README

_retriever_instance: Optional[HybridRetriever] = None

def get_retriever() -> HybridRetriever:
    """Lazy-load singleton HybridRetriever."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = HybridRetriever()
    return _retriever_instance

def get_llm(model: Optional[str] = None) -> Optional[ChatGroq]:
    """Initialize Groq chat model if GROQ_API_KEY is present."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key.startswith("gsk_your_"):
        return None
    model_name = (model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")).strip()
    try:
        return ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=0.1
        )
    except Exception as e:
        print(f"Warning: Failed to initialize ChatGroq ({model_name}): {e}")
        if model_name != "openai/gpt-oss-120b":
            try:
                return ChatGroq(
                    model="openai/gpt-oss-120b",
                    api_key=api_key,
                    temperature=0.1
                )
            except Exception:
                pass
        return None

def supervisor(state: AgentState) -> Dict[str, Any]:
    """Classify user query and decide next routing agent ('rag_agent' or 'quant_agent')."""
    messages = state.get("messages", [])
    if not messages:
        return {"next_agent": "rag_agent"}

    user_query = messages[-1].content.strip()

    # Rule-based fast paths to avoid an extra LLM round-trip on clear queries
    quant_keywords = [
        "volatility", "regime", "garch", "hmm", "nifty", "sharpe",
        "market summary", "market data", "backtest", "drawdown", "oof auc"
    ]
    compliance_keywords = [
        "regulation", "circular", "sebi", "rbi", "dpdpa", "dpdp", "lodr", "sast", "icdr",
        "schedule iii", "open offer", "data fiduciary", "data principal", "escrow",
        "anchor investor", "public shareholding", "board of directors", "independent director"
    ]
    query_lower = user_query.lower()
    has_quant_keyword = any(keyword in query_lower for keyword in quant_keywords)
    has_compliance_keyword = any(keyword in query_lower for keyword in compliance_keywords)
    if has_quant_keyword and not has_compliance_keyword:
        return {"next_agent": "quant_agent"}
    if has_compliance_keyword and not has_quant_keyword:
        return {"next_agent": "rag_agent"}

    # Attempt LLM-based classification if available
    llm = get_llm()
    if llm:
        try:
            prompt = [
                SystemMessage(
                    content=(
                        "You are an expert query classifier for a compliance and quantitative finance platform.\n"
                        "Classify the user query into exactly one of these two agent names:\n"
                        "- 'quant_agent': Questions about real-time market data, volatility regimes, GARCH, HMM, Sharpe ratio, Nifty 50 stats.\n"
                        "- 'rag_agent': Questions about SEBI, RBI, DPDPA rules, circulars, compliance, LODR, SAST, ICDR, disclosure, penalties, legal requirements.\n"
                        "Respond ONLY with 'rag_agent' or 'quant_agent' and nothing else."
                    )
                ),
                HumanMessage(content=user_query)
            ]
            response = llm.invoke(prompt)
            decision = response.content.strip().lower()
            if "quant_agent" in decision:
                return {"next_agent": "quant_agent"}
            return {"next_agent": "rag_agent"}
        except Exception as e:
            print(f"Supervisor LLM fallback: {e}")

    return {"next_agent": "rag_agent"}

def rag_agent(state: AgentState) -> Dict[str, Any]:
    """Retrieve relevant regulatory chunks and generate an auditable answer citing sources."""
    messages = state.get("messages", [])
    user_query = messages[-1].content if messages else ""

    retriever = get_retriever()
    retrieved_chunks = retriever.retrieve(user_query, k=5)

    top_score = (max((chunk.get("dense_score", 0.0) for chunk in retrieved_chunks), default=0.0) or retrieved_chunks[0].get("rerank_score", 0.0)) if retrieved_chunks else 0.0

    if not retrieved_chunks or top_score < RAG_RELEVANCE_THRESHOLD:
        return {
            "messages": [
                AIMessage(content=(
                    "I don't have that information in the regulatory documents I have access to. "
                    "Try rephrasing with a specific regulation, section number, or keyword "
                    "(e.g. SEBI LODR, SAST, ICDR, RBI model risk, DPDPA)."
                ))
            ],
            "sources": [],
        }

    # Format context and citations
    context_blocks = []
    sources_summary = []
    for index, chunk in enumerate(retrieved_chunks, start=1):
        source_name = chunk.get("source", "sebi_rbi_docs")
        page = chunk.get("page", 1)
        text = chunk.get("text", "").strip()
        context_blocks.append(f"[Source {index}: {source_name} (Page {page})]\n{text}")
        sources_summary.append({
            "source": source_name,
            "page": page,
            "text": text,
            "score": chunk.get("rerank_score", 0.0)
        })

    combined_context = "\n\n".join(context_blocks)
    llm = get_llm()

    if llm:
        try:
            system_prompt = (
                "You are an authoritative regulatory compliance assistant specialized in Indian financial regulations "
                "(SEBI LODR, SEBI SAST, SEBI ICDR, RBI directions, and DPDPA 2023).\n\n"
                "CRITICAL INSTRUCTIONS:\n"
                "1. You MUST answer using ONLY the provided regulatory context.\n"
                "2. Do NOT extrapolate, speculate, or introduce external knowledge not grounded in the context.\n"
                "3. If the context does not contain the answer, explicitly state: 'I don't have that information in the regulatory documents.'\n"
                "4. Explicitly cite your sources with regulation names, sections, and page numbers as indicated in the context.\n"
                "5. Maintain a professional, concise, and audit-ready compliance tone."
            )
            user_prompt = f"REGULATORY CONTEXT:\n{combined_context}\n\nUSER QUESTION:\n{user_query}\n\nCOMPLIANCE ANSWER:"
            ai_message = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
            answer = ai_message.content.strip()
            return {
                "messages": [AIMessage(content=answer)],
                "sources": sources_summary,
            }
        except Exception as error:
            print(f"RAG agent Groq LLM call failed: {error}")
            try:
                fallback_llm = get_llm(model="llama-3.3-70b-versatile")
                if fallback_llm:
                    ai_message = fallback_llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
                    answer = ai_message.content.strip()
                    return {
                        "messages": [AIMessage(content=answer)],
                        "sources": sources_summary,
                    }
            except Exception as fallback_error:
                print(f"RAG agent fallback LLM call failed: {fallback_error}")

    # Deterministic grounded extraction fallback
    top_chunk = retrieved_chunks[0]
    fallback_answer = (
        f"[Grounded Regulatory Extract]\n"
        f"Based on {top_chunk.get('source', 'SEBI document')} (Page {top_chunk.get('page', 1)}):\n"
        f"{top_chunk.get('text', '')[:400]}...\n\n"
        f"Citations: {', '.join({chunk.get('source', 'unknown') for chunk in retrieved_chunks})}"
    )
    return {
        "messages": [AIMessage(content=fallback_answer)],
        "sources": sources_summary,
    }

def quant_agent(state: AgentState) -> Dict[str, Any]:
    """Fetch real-time market data and volatility regimes from VIP API and format answer."""
    messages = state.get("messages", [])
    user_query = messages[-1].content if messages else ""

    p1_url = os.getenv("P1_API_URL", "https://volatility-intelligence-platform.onrender.com").rstrip("/")
    market_data = None
    error_msg = None

    try:
        with httpx.Client(timeout=8.0) as client:
            latest_response = client.get(f"{p1_url}/forecast/latest")
            backtest_response = client.get(f"{p1_url}/backtest")
            if latest_response.status_code == 200:
                latest_json = latest_response.json()
                backtest_json = backtest_response.json() if backtest_response.status_code == 200 else {}
                market_data = {"latest": latest_json, "backtest": backtest_json}
            else:
                error_msg = f"Volatility API returned HTTP status {latest_response.status_code}"
    except Exception as error:
        error_msg = f"Could not reach Volatility API at {p1_url} ({str(error)})"

    if error_msg or not market_data:
        fallback = (
            f"Volatility Intelligence Platform API is currently unavailable ({error_msg or 'No response'}). "
            f"Ensure the service is reachable at {p1_url} to access live regime classifications, "
            f"GARCH/HAR forecasts, and backtest statistics."
        )
        return {
            "messages": [AIMessage(content=fallback)],
            "sources": [{"source": "Volatility API (Offline)", "text": fallback, "score": 0.0}],
        }

    latest = market_data.get("latest", {}) if isinstance(market_data.get("latest"), dict) else {}
    backtest = market_data.get("backtest", {}) if isinstance(market_data.get("backtest"), dict) else {}
    buy_and_hold = backtest.get("buy_and_hold", {}) if isinstance(backtest.get("buy_and_hold"), dict) else {}
    garch_15 = (backtest.get("strategies", {}) or {}).get("garch_target_15", {}) if isinstance(backtest.get("strategies"), dict) else {}

    def _pct(value):
        return f"{float(value) * 100:.2f}%" if isinstance(value, (int, float)) else "N/A"

    def _num(value, fmt=".3f"):
        return f"{float(value):{fmt}}" if isinstance(value, (int, float)) else "N/A"

    as_of = latest.get("as_of") or "Unknown"
    regime = latest.get("regime") or "Unknown"
    high_regime_prob = _num(latest.get("p_high_regime"))
    har_vol = _pct(latest.get("har_vol_ann"))
    garch_vol = _pct(latest.get("garch_vol_ann"))
    realized_5d = _pct(latest.get("realized_5d_vol_ann"))

    buy_and_hold_sharpe = _num(buy_and_hold.get("sharpe"))
    buy_and_hold_drawdown = _pct(buy_and_hold.get("max_drawdown"))
    garch_15_sharpe = _num(garch_15.get("sharpe"))
    garch_15_drawdown = _pct(garch_15.get("max_drawdown"))

    market_context = (
        f"As of: {as_of}\n"
        f"Regime: {regime} (P(high-vol) = {high_regime_prob})\n"
        f"HAR-RV 5d Forecast Vol (ann.): {har_vol}\n"
        f"GARCH(1,1)-t 5d Forecast Vol (ann.): {garch_vol}\n"
        f"Realized 5d Vol (ann.): {realized_5d}\n"
        f"Overlay Backtest (garch_target_15): Sharpe {garch_15_sharpe}, Max Drawdown {garch_15_drawdown}\n"
        f"Buy & Hold Benchmark: Sharpe {buy_and_hold_sharpe}, Max Drawdown {buy_and_hold_drawdown}"
    )

    llm = get_llm()
    if llm:
        try:
            system_prompt = (
                "You are a quantitative finance analyst. Summarize only the provided market regime, "
                "volatility forecast, and backtest numbers clearly and concisely. Never invent missing metrics."
            )
            user_prompt = f"MARKET DATA:\n{market_context}\n\nUSER QUESTION:\n{user_query}\n\nANALYSIS:"
            ai_message = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
            return {
                "messages": [AIMessage(content=ai_message.content.strip())],
                "sources": [{"source": f"VIP API ({p1_url}/forecast/latest)", "text": market_context, "score": 1.0}],
            }
        except Exception as error:
            print(f"Quant agent Groq LLM call failed: {error}")

    summary = (
        f"As of {as_of} — Regime: {regime} (P(high-vol)={high_regime_prob}). "
        f"5d Forecast Vol: HAR-RV {har_vol}, GARCH(1,1)-t {garch_vol} (Realized 5d: {realized_5d}). "
        f"Overlay garch_target_15 Sharpe {garch_15_sharpe} (Max DD {garch_15_drawdown}) vs Buy & Hold Sharpe {buy_and_hold_sharpe} (Max DD {buy_and_hold_drawdown})."
    )
    return {
        "messages": [AIMessage(content=summary)],
        "sources": [{"source": f"VIP API ({p1_url}/forecast/latest)", "text": market_context, "score": 1.0}],
    }

def route_decision(state: AgentState) -> str:
    """Conditional edge router function."""
    agent = state.get("next_agent", "rag_agent")
    if agent == "quant_agent":
        return "quant_agent"
    return "rag_agent"

def build_graph():
    """Build and compile the LangGraph StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor)
    builder.add_node("rag_agent", rag_agent)
    builder.add_node("quant_agent", quant_agent)

    builder.set_entry_point("supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_decision,
        {
            "rag_agent": "rag_agent",
            "quant_agent": "quant_agent"
        }
    )
    builder.add_edge("rag_agent", END)
    builder.add_edge("quant_agent", END)

    return builder.compile()
