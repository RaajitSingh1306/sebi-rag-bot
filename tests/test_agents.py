"""Hermetic tests for LangGraph multi-agent system (supervisor, rag_agent, quant_agent)."""
from langchain_core.messages import AIMessage, HumanMessage
from backend import agents
from backend.agents import AgentState, build_graph, supervisor


def test_build_graph_compiles():
    graph = build_graph()
    assert graph is not None


def test_supervisor_routes_regulatory_query():
    state: AgentState = {
        "messages": [HumanMessage(content="What are SEBI's minimum public shareholding requirements under LODR?")],
        "next_agent": "",
        "sources": [],
    }
    decision = supervisor(state)
    assert decision.get("next_agent") == "rag_agent"


def test_supervisor_routes_quant_query():
    state: AgentState = {
        "messages": [HumanMessage(content="What is the current Nifty volatility regime and Sharpe ratio?")],
        "next_agent": "",
        "sources": [],
    }
    decision = supervisor(state)
    assert decision.get("next_agent") == "quant_agent"


def test_graph_rag_execution():
    graph = build_graph()
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="What is SEBI LODR Regulation 38?")],
            "next_agent": "",
            "sources": [],
        }
    )
    messages = result.get("messages", [])
    assert len(messages) >= 2
    assert len(messages[-1].content) > 20
    assert len(result.get("sources", [])) > 0


def test_graph_rag_relevance_threshold_fallback():
    graph = build_graph()
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="what is the weather in Mumbai today")],
            "next_agent": "",
            "sources": [],
        }
    )
    messages = result.get("messages", [])
    assert len(messages) >= 2
    assert "I don't have that information" in messages[-1].content
    assert result.get("sources") == []


def test_graph_quant_execution():
    graph = build_graph()
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="Show me current volatility regime statistics.")],
            "next_agent": "",
            "sources": [],
        }
    )
    messages = result.get("messages", [])
    assert len(messages) >= 2
    assert len(messages[-1].content) > 20


def test_rag_llm_generation_and_fallback_chain(monkeypatch):
    """Hermetic replacement for previously skipped live-Groq test: verifies LLM grounded
    generation on RAG-04 as well as primary -> llama-3.3-70b-versatile fallback -> extract fallback.
    """
    seen_prompts = []

    class FakeLLM:
        def invoke(self, msgs):
            seen_prompts.append(msgs[-1].content)
            assert "not less than fifty per cent" in msgs[-1].content.lower()
            return AIMessage(
                content="At least 50% of the board must be non-executive directors, and at least one-third must be independent under Regulation 17(1)."
            )

    monkeypatch.setattr(agents, "get_llm", lambda model=None: FakeLLM())
    graph = build_graph()
    res = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Under SEBI LODR, what share of the board must be non-executive directors, and how many independent directors are needed when the chairperson is non-executive?"
                )
            ],
            "next_agent": "",
            "sources": [],
        }
    )
    ans = res["messages"][-1].content
    assert "50%" in ans and "100%" not in ans
    assert len(seen_prompts) == 1  # compliance fast-path skipped supervisor LLM call

    # Test primary LLM failure -> llama-3.3-70b-versatile retry -> deterministic extract fallback
    tried_models = []

    class FailingLLM:
        def invoke(self, msgs):
            raise RuntimeError("simulated Groq outage")

    def fake_get_llm(model=None):
        tried_models.append(model)
        return FailingLLM()

    monkeypatch.setattr(agents, "get_llm", fake_get_llm)
    res_fb = graph.invoke(
        {
            "messages": [HumanMessage(content="What percentage of public shareholding must listed companies maintain under SEBI LODR?")],
            "next_agent": "",
            "sources": [],
        }
    )
    assert tried_models == [None, "llama-3.3-70b-versatile"]
    assert res_fb["messages"][-1].content.startswith("[Grounded Regulatory Extract]")


def test_graph_rag_on_topic_answer_not_refusal():
    graph = build_graph()
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="Within how many hours must a listed entity disclose a Schedule III Part A event?")],
            "next_agent": "",
            "sources": [],
        }
    )
    answer = result["messages"][-1].content
    assert "Try rephrasing with a specific regulation" not in answer
    assert len(result.get("sources", [])) > 0


def test_graph_rag_far_off_queries_refused():
    graph = build_graph()
    for q in ("who won the cricket match yesterday", "recipe for butter chicken"):
        result = graph.invoke({"messages": [HumanMessage(content=q)], "next_agent": "", "sources": []})
        assert "I don't have that information" in result["messages"][-1].content
        assert result.get("sources") == []


def test_quant_agent_uses_v2_endpoints_and_no_hardcoded_defaults(monkeypatch):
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
                return FakeResp(
                    200,
                    {
                        "as_of": "2026-12-09",
                        "regime": "low-vol",
                        "p_high_regime": 0.123,
                        "har_vol_ann": 0.145,
                        "garch_vol_ann": 0.152,
                        "realized_5d_vol_ann": 0.138,
                    },
                )
            if url.endswith("/backtest"):
                return FakeResp(200, {})
            return FakeResp(404, {})

    monkeypatch.setattr(agents.httpx, "Client", FakeClient)
    monkeypatch.setattr(agents, "get_llm", lambda model=None: None)

    out = agents.quant_agent(
        {
            "messages": [HumanMessage(content="What is the Sharpe ratio and volatility regime?")],
            "next_agent": "quant_agent",
            "sources": [],
        }
    )
    text = out["messages"][0].content
    assert any(u.endswith("/forecast/latest") for u in called_urls)
    assert any(u.endswith("/backtest") for u in called_urls)
    assert "low-vol" in text
    assert "N/A" in text
    for forbidden in ("0.968", "0.873", "-25.92%"):
        assert forbidden not in text
