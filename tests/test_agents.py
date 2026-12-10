"""Tests for LangGraph multi-agent system (supervisor, rag_agent, quant_agent)."""
import os
import pytest
from langchain_core.messages import HumanMessage
from backend.agents import build_graph, supervisor, AgentState

has_groq_key = bool(os.getenv("GROQ_API_KEY") and not os.getenv("GROQ_API_KEY").startswith("gsk_your_"))

def test_build_graph_compiles():
    """Verify that the LangGraph StateGraph builds and compiles without errors."""
    graph = build_graph()
    assert graph is not None

def test_supervisor_routes_regulatory_query():
    """Verify that a SEBI compliance query routes to rag_agent."""
    state: AgentState = {
        "messages": [HumanMessage(content="What are SEBI's minimum public shareholding requirements under LODR?")],
        "next_agent": "",
        "sources": []
    }
    decision = supervisor(state)
    assert decision.get("next_agent") == "rag_agent"

def test_supervisor_routes_quant_query():
    """Verify that a market volatility / Sharpe query routes to quant_agent."""
    state: AgentState = {
        "messages": [HumanMessage(content="What is the current Nifty volatility regime and Sharpe ratio?")],
        "next_agent": "",
        "sources": []
    }
    decision = supervisor(state)
    assert decision.get("next_agent") == "quant_agent"

def test_graph_rag_execution():
    """Verify graph execution for compliance query returns answer and sources."""
    graph = build_graph()
    result = graph.invoke({
        "messages": [HumanMessage(content="What is SEBI LODR Regulation 38?")],
        "next_agent": "",
        "sources": []
    })
    messages = result.get("messages", [])
    assert len(messages) >= 2
    answer = messages[-1].content
    assert len(answer) > 20
    assert "sources" in result

def test_graph_rag_relevance_threshold_fallback():
    """Verify out-of-scope queries below relevance threshold return graceful fallback without citations."""
    graph = build_graph()
    result = graph.invoke({
        "messages": [HumanMessage(content="what is the weather in Mumbai today")],
        "next_agent": "",
        "sources": []
    })
    messages = result.get("messages", [])
    assert len(messages) >= 2
    answer = messages[-1].content
    assert "I don't have that information" in answer
    assert result.get("sources") == []

def test_graph_quant_execution():
    """Verify graph execution for quant query returns answer gracefully even if P1 is offline."""
    graph = build_graph()
    result = graph.invoke({
        "messages": [HumanMessage(content="Show me current volatility regime statistics.")],
        "next_agent": "",
        "sources": []
    })
    messages = result.get("messages", [])
    assert len(messages) >= 2
    answer = messages[-1].content
    assert len(answer) > 20

@pytest.mark.skipif(not has_groq_key, reason="GROQ_API_KEY not configured for live LLM tests")
def test_groq_live_rag_answer():
    """Test live generation with Groq Llama 3.3 70B."""
    graph = build_graph()
    result = graph.invoke({
        "messages": [HumanMessage(content="What percentage of public shareholding must listed companies maintain under SEBI rules?")],
        "next_agent": "",
        "sources": []
    })
    answer = result["messages"][-1].content
    assert len(answer) > 30
    assert any(term in answer.lower() for term in ["25", "shareholding", "sebi", "lodr"])


def test_graph_rag_on_topic_answer_not_refusal():
    """On-topic query passes the dense floor: sources are returned and it is not the floor refusal."""
    graph = build_graph()
    result = graph.invoke({
        "messages": [HumanMessage(content="Within how many hours must a listed entity disclose a Schedule III Part A event?")],
        "next_agent": "",
        "sources": []
    })
    answer = result["messages"][-1].content
    assert "Try rephrasing with a specific regulation" not in answer
    assert len(result.get("sources", [])) > 0


def test_graph_rag_far_off_queries_refused():
    """Far-off queries (measured top dense cosine 0.15 to 0.25) are refused by the dense floor, with no citations."""
    graph = build_graph()
    for q in ("who won the cricket match yesterday", "recipe for butter chicken"):
        result = graph.invoke({"messages": [HumanMessage(content=q)], "next_agent": "", "sources": []})
        assert "I don't have that information" in result["messages"][-1].content
        assert result.get("sources") == []


def test_quant_agent_uses_v2_endpoints_and_no_hardcoded_defaults(monkeypatch):
    """Verify quant_agent calls /forecast/latest and /backtest and never emits hard-coded Sharpe defaults."""
    from unittest.mock import MagicMock
    from backend import agents

    class FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    called_urls = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            called_urls.append(url)
            if url.endswith("/forecast/latest"):
                return FakeResp(200, {
                    "as_of": "2026-12-09",
                    "regime": "low-vol",
                    "p_high_regime": 0.123,
                    "har_vol_ann": 0.145,
                    "garch_vol_ann": 0.152,
                    "realized_5d_vol_ann": 0.138,
                })
            if url.endswith("/backtest"):
                return FakeResp(200, {})  # omit buy_and_hold and strategies
            return FakeResp(404, {})

    monkeypatch.setattr(agents.httpx, "Client", FakeClient)
    monkeypatch.setattr(agents, "get_llm", lambda model=None: None)

    out = agents.quant_agent({
        "messages": [HumanMessage(content="What is the Sharpe ratio and volatility regime?")],
        "next_agent": "quant_agent",
        "sources": [],
    })
    text = out["messages"][0].content
    assert any(u.endswith("/forecast/latest") for u in called_urls)
    assert any(u.endswith("/backtest") for u in called_urls)
    assert "low-vol" in text
    assert "N/A" in text
    for forbidden in ("0.968", "0.873", "-25.92%"):
        assert forbidden not in text
