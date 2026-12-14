"""Hermetic offline test fixtures for sebi-rag-bot.
Eliminates HuggingFace/fastembed downloads, live Groq calls, Qdrant disk locks,
and external Render HTTP calls during pytest / CI runs.
"""
import hashlib
from typing import Any, Dict, List
import numpy as np
import pytest

from backend import agents
from backend.retriever import HybridRetriever, tokenize_for_bm25


TOPIC_CLUSTERS = [
    ({"sebi", "lodr", "listed", "regulation"}, "topic_sebi_lodr"),
    ({"public", "shareholding", "minimum", "38", "25"}, "topic_mps_38"),
    ({"schedule", "iii", "hours", "disclose", "disclosure", "event", "part"}, "topic_sched3_30"),
    ({"board", "directors", "executive", "independent", "chairperson", "17"}, "topic_board_17"),
    ({"sast", "acquirer", "open", "offer", "voting", "escrow"}, "topic_sast"),
    ({"icdr", "ipo", "tangible", "anchor", "allotment", "lock"}, "topic_icdr"),
    ({"dpdp", "dpdpa", "fiduciary", "breach", "principal", "penalty"}, "topic_dpdpa"),
    ({"rbi", "model", "validation", "tiering", "regulated"}, "topic_rbi_mrm"),
]


def deterministic_embed_384(text: str) -> List[float]:
    """Deterministic 384-dim unit vector combining unique token projections with domain
    concept axes so on-topic queries match statutory chunks (>= 0.40 cosine floor) while
    off-topic queries ('weather in Mumbai', 'butter chicken') score ~0.0 (< 0.40).
    """
    vec = np.zeros(384, dtype=np.float32)
    tokens = tokenize_for_bm25(text)
    if not tokens:
        return vec.tolist()
    uniq = sorted(set(tokens))
    weighted_feats = [(t, 1.0) for t in uniq]
    tset = set(uniq)
    for vocab, label in TOPIC_CLUSTERS:
        hits = len(tset & vocab)
        if hits > 0:
            weighted_feats.append((label, 3.0 * min(hits, 3)))
    for feat, w in weighted_feats:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        for j in range(0, 24, 2):
            idx = ((digest[j] << 8) | digest[j + 1]) % 384
            sign = w if (digest[(j + 12) % 32] & 1) == 0 else -w
            vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


RAW_FIXTURE_CLAUSES: List[Dict[str, Any]] = [
    {
        "chunk_id": "sebi_lodr_2015_p28_c1",
        "source": "sebi_lodr_2015.pdf",
        "section": "Regulation 17: Board of Directors",
        "page": 28,
        "text": (
            "[SEBI LODR | Regulation 17: Board of Directors] Regulation 17. (1) The composition of board of directors "
            "of the listed entity shall be as follows: (a) board of directors shall have an optimum combination of "
            "executive and non-executive directors with at least one woman director and not less than fifty per cent. "
            "of the board of directors shall comprise of non-executive directors; (b) where the chairperson of the "
            "board of directors is a non-executive director, at least one-third of the board of directors shall "
            "comprise of independent directors and where the listed entity does not have a regular non-executive "
            "chairperson, at least half of the board of directors shall comprise of independent directors."
        ),
    },
    {
        "chunk_id": "sebi_lodr_2015_p58_c2",
        "source": "sebi_lodr_2015.pdf",
        "section": "Regulation 30: Disclosure of events or information",
        "page": 58,
        "text": (
            "[SEBI LODR | Regulation 30: Disclosure of events or information] Regulation 30(6). The listed entity shall "
            "first disclose to the stock exchange all events or information which are material in terms of the "
            "provisions of this regulation as soon as reasonably possible and in any case not later than twenty four "
            "hours from the occurrence of the event or information under Part A of Schedule III."
        ),
    },
    {
        "chunk_id": "sebi_lodr_2015_p72_c3",
        "source": "sebi_lodr_2015.pdf",
        "section": "Regulation 38: Minimum Public Shareholding",
        "page": 72,
        "text": (
            "[SEBI LODR | Regulation 38: Minimum Public Shareholding] Regulation 38. The listed entity shall comply "
            "with the minimum public shareholding requirements specified in Rule 19(2) and Rule 19A of the Securities "
            "Contracts (Regulation) Rules, 1957, maintaining at least 25 per cent public shareholding at all times."
        ),
    },
    {
        "chunk_id": "sebi_sast_regulations_p8_c1",
        "source": "sebi_sast_regulations.pdf",
        "section": "Regulation 3: Substantial acquisition of shares or voting rights",
        "page": 8,
        "text": (
            "[SEBI SAST | Regulation 3: Substantial acquisition of shares or voting rights] Regulation 3(1). No "
            "acquirer shall acquire shares or voting rights in a target company which taken together with shares or "
            "voting rights, if any, held by him and by persons acting in concert with him in such target company, "
            "entitle them to exercise twenty-five per cent or more of the voting rights in such target company unless "
            "the acquirer makes a public announcement of an open offer for acquiring shares of such target company."
        ),
    },
    {
        "chunk_id": "sebi_sast_regulations_p17_c2",
        "source": "sebi_sast_regulations.pdf",
        "section": "Regulation 7: Offer Size",
        "page": 17,
        "text": (
            "[SEBI SAST | Regulation 7: Offer Size] Regulation 7(1). The open offer for acquiring shares to be made by "
            "the acquirer and persons acting in concert with him under regulation 3 and regulation 4 shall be for at "
            "least twenty six per cent of total shares of the target company, as of tenth working day from the closure "
            "of the tendering period."
        ),
    },
    {
        "chunk_id": "sebi_sast_regulations_p49_c3",
        "source": "sebi_sast_regulations.pdf",
        "section": "Regulation 17: Provision of escrow",
        "page": 49,
        "text": (
            "[SEBI SAST | Regulation 17: Provision of escrow] Regulation 17(1). Not later than two working days prior "
            "to the date of the detailed public statement of the open offer for acquiring shares, the acquirer shall "
            "create an escrow account: on the first five hundred crore rupees, an amount equal to twenty-five per cent "
            "and on the balance consideration, an additional amount equal to ten per cent."
        ),
    },
    {
        "chunk_id": "sebi_icdr_2018_p15_c1",
        "source": "sebi_icdr_2018.pdf",
        "section": "Regulation 6: Eligibility requirements for an initial public offer",
        "page": 15,
        "text": (
            "[SEBI ICDR | Regulation 6: Eligibility requirements for an initial public offer] Regulation 6(1)(a). An "
            "issuer shall be eligible to make an initial public offer only if it has net tangible assets of at least "
            "three crore rupees, calculated on a restated and consolidated basis, in each of the preceding three full "
            "years, of which not more than fifty per cent are held in monetary assets."
        ),
    },
    {
        "chunk_id": "sebi_icdr_2018_p444_c2",
        "source": "sebi_icdr_2018.pdf",
        "section": "Schedule XIII: Anchor Investor Lock-in",
        "page": 444,
        "text": (
            "[SEBI ICDR | Schedule XIII: Anchor Investor Lock-in] There shall be a lock-in of 90 days on fifty per "
            "cent of the shares allotted to the anchor investors from the date of allotment, and a lock-in of 30 days "
            "on the remaining fifty per cent of the shares allotted to the anchor investors from the date of allotment."
        ),
    },
    {
        "chunk_id": "dpdpa_2023_p7_c1",
        "source": "dpdpa_2023.pdf",
        "section": "Section 8: General obligations of Data Fiduciary",
        "page": 7,
        "text": (
            "[DPDP Act 2023 | Section 8: General obligations of Data Fiduciary] Section 8(6). In the event of a "
            "personal data breach, the Data Fiduciary shall give the Board and each affected Data Principal, "
            "intimation of such breach in such form and manner as may be prescribed."
        ),
    },
    {
        "chunk_id": "dpdpa_2023_p21_c2",
        "source": "dpdpa_2023.pdf",
        "section": "Schedule: Penalties",
        "page": 21,
        "text": (
            "[DPDP Act 2023 | Schedule: Penalties] Breach in observing the obligation of Data Fiduciary to take "
            "reasonable security safeguards to prevent personal data breach under sub-section (5) of section 8: "
            "penalty may extend to two hundred and fifty crore rupees."
        ),
    },
    {
        "chunk_id": "rbi_mrm_2026_p10_c1",
        "source": "rbi_model_risk_guidance_draft_2026.pdf",
        "section": "Para 29 & 46: Model Validation and Third-Party Models",
        "page": 10,
        "text": (
            "[RBI Model Risk Guidance | CHAPTER III | B. Model Validation] Para 29. Regulated entities shall ensure "
            "that all models, including third-party models, are subject to independent validation prior to deployment, "
            "with risk-based model tiering across materiality and complexity."
        ),
    },
]


def build_fixture_chunks() -> List[Dict[str, Any]]:
    chunks = []
    for item in RAW_FIXTURE_CLAUSES:
        c = dict(item)
        c["doc_type"] = "regulation"
        c["_vector"] = deterministic_embed_384(c["text"])
        chunks.append(c)
    return chunks


@pytest.fixture()
def fixture_chunks() -> List[Dict[str, Any]]:
    return build_fixture_chunks()


@pytest.fixture(autouse=True)
def hermetic_offline_env(monkeypatch):
    """Force every test to run offline without HuggingFace downloads, Groq calls, or Render timeouts."""
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(
        HybridRetriever,
        "encode_text",
        lambda self, text: deterministic_embed_384(text),
    )
    mem_retriever = HybridRetriever(all_chunks=build_fixture_chunks())
    monkeypatch.setattr(agents, "_retriever_instance", mem_retriever)
    monkeypatch.setattr(agents, "_graph_cache", None, raising=False)

    # Default fast offline response if quant_agent probes external Render URL
    class _OfflineClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            raise ConnectionError("Offline hermetic test environment")

    monkeypatch.setattr(agents.httpx, "Client", _OfflineClient)
    return mem_retriever
