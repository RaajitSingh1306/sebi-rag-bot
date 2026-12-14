"""Hermetic tests for FastAPI endpoints (/health, /query, /eval-summary, /)."""
from fastapi.testclient import TestClient
from backend import agents
import backend.main as main_mod
from backend.retriever import HybridRetriever

client = TestClient(main_mod.app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data.get("service") == "SEBI RAG Bot"
    assert "endpoints" in data


def test_health_endpoint_reports_qdrant_status(monkeypatch):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data.get("status") == "ok"
    assert data.get("version") == "1.0.0"
    assert data.get("qdrant_ok") is True
    assert data.get("chunks_loaded", 0) > 0

    # Verify degraded reporting when Qdrant index is empty / unreachable
    empty_retriever = HybridRetriever(all_chunks=[])
    monkeypatch.setattr(agents, "_retriever_instance", empty_retriever)
    resp_deg = client.get("/health")
    assert resp_deg.status_code == 200
    deg = resp_deg.json()
    assert deg.get("status") == "degraded"
    assert deg.get("qdrant_ok") is False
    assert deg.get("chunks_loaded") == 0


def test_query_compliance_endpoint():
    main_mod._graph = None
    payload = {"question": "What is minimum public shareholding under SEBI LODR?"}
    response = client.post("/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["answer"]) > 20
    assert len(data["sources"]) > 0
    assert data["agent_used"] == "rag_agent"


def test_query_quant_endpoint():
    main_mod._graph = None
    payload = {"question": "What is the current market volatility regime and Sharpe ratio?"}
    response = client.post("/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert data.get("agent_used") == "quant_agent"


def test_eval_summary_endpoint():
    response = client.get("/eval-summary")
    assert response.status_code in [200, 404]
    assert isinstance(response.json(), dict)


def test_invalid_query_validation():
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422
