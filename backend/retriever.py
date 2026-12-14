"""Hybrid Retriever combining Dense Semantic Search (Qdrant Cloud or local),
Sparse Keyword Search (BM25Okapi), and lightweight Hybrid Scoring.
Optimized for low memory footprint (fastembed / ONNX, with SentenceTransformer fallback).
"""
import os
import re
from typing import Any, Dict, List, Optional
import numpy as np
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

COLLECTION_NAME = "sebi_rbi_docs"
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
USE_LOCAL_MODELS = os.getenv("USE_LOCAL_MODELS", "true").lower() != "false"

STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
    "both", "but", "by", "could", "did", "do", "does", "doing", "down", "during", "each",
    "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here",
    "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now",
    "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "with", "you", "your",
    "yours", "yourself", "yourselves"
}


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric words for BM25 matching, excluding common stop words."""
    tokens = re.findall(r"[a-zA-Z0-9_%]+", text.lower())
    filtered = [t for t in tokens if t not in STOP_WORDS]
    return filtered if filtered else tokens


def _chunk_key(payload: Dict[str, Any]) -> str:
    cid = payload.get("chunk_id")
    if cid:
        return str(cid)
    return f"{payload.get('source', 'unknown')}::{payload.get('page', 1)}::{payload.get('text', '')}"


_shared_client: Optional[QdrantClient] = None


def get_shared_client(url: Optional[str] = None, api_key: Optional[str] = None) -> QdrantClient:
    """Return a process-wide shared QdrantClient to avoid local file locking conflicts."""
    global _shared_client
    if _shared_client is not None:
        return _shared_client
    local_only = os.getenv("QDRANT_LOCAL_ONLY", "").lower() in ("1", "true", "yes")
    if not local_only and url and api_key:
        _shared_client = QdrantClient(url=url, api_key=api_key)
    elif not local_only and os.getenv("QDRANT_URL") and os.getenv("QDRANT_API_KEY"):
        _shared_client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
    else:
        _shared_client = QdrantClient(path="./qdrant_data")
    return _shared_client


class HybridRetriever:
    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        all_chunks: Optional[List[Any]] = None,
        client: Optional[QdrantClient] = None,
        model_name: Optional[str] = None,
    ):
        self.model_name = model_name or DEFAULT_EMBEDDING_MODEL
        self._embedder = None
        self._embedder_type = None
        self._vectors_by_key: Dict[str, np.ndarray] = {}
        self.qdrant_ok = False

        if all_chunks is not None:
            self.client = client
            if all_chunks and isinstance(all_chunks[0], str):
                self.chunks = [
                    {"text": text, "source": "unknown", "doc_type": "regulation", "chunk_id": f"mem_{i}"}
                    for i, text in enumerate(all_chunks)
                ]
            else:
                self.chunks = [dict(c) for c in all_chunks]
            for c in self.chunks:
                vec = c.get("_vector")
                if vec is not None:
                    self._vectors_by_key[_chunk_key(c)] = np.asarray(vec, dtype=np.float32)
            self.qdrant_ok = len(self.chunks) > 0
        else:
            self.client = client if client is not None else get_shared_client(url=url, api_key=api_key)
            try:
                points = []
                offset = None
                while True:
                    batch, offset = self.client.scroll(
                        collection_name=COLLECTION_NAME,
                        limit=2048,
                        offset=offset,
                        with_payload=True,
                        with_vectors=True,
                    )
                    points.extend(batch)
                    if offset is None or len(points) >= 20_000:
                        break
                self.chunks = []
                for p in points:
                    if not p.payload:
                        continue
                    payload = dict(p.payload)
                    self.chunks.append(payload)
                    if p.vector is not None and isinstance(p.vector, (list, np.ndarray)):
                        self._vectors_by_key[_chunk_key(payload)] = np.asarray(p.vector, dtype=np.float32)
                self.qdrant_ok = len(self.chunks) > 0
            except Exception as e:
                print(f"Warning: could not scroll chunks from Qdrant: {e}")
                self.chunks = []
                self.qdrant_ok = False

        self._key_to_idx: Dict[str, int] = {}
        if self.chunks:
            for idx, c in enumerate(self.chunks):
                self._key_to_idx[_chunk_key(c)] = idx
            tokenized_corpus = [tokenize_for_bm25(c.get("text", "")) for c in self.chunks]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            self.bm25 = None

        self.cross_encoder = None

    def _get_embedder(self):
        """Lazy load lightweight embedder on first demand (offline-cache safe)."""
        if not USE_LOCAL_MODELS:
            return None

        if self._embedder is not None:
            return self._embedder

        try:
            from fastembed import TextEmbedding
            self._embedder = TextEmbedding(model_name=self.model_name)
            self._embedder_type = "fastembed"
            return self._embedder
        except Exception as e:
            print(f"fastembed not available ({e}), trying sentence-transformers...")

        try:
            from sentence_transformers import SentenceTransformer
            try:
                self._embedder = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._embedder = SentenceTransformer(self.model_name)
            self._embedder_type = "sentence_transformers"
            return self._embedder
        except Exception as e:
            print(f"sentence-transformers not available: {e}")

        self._embedder_type = None
        return None

    def encode_text(self, text: str) -> Optional[List[float]]:
        """Encode a single text string into a normalized embedding vector."""
        embedder = self._get_embedder()
        if embedder is None:
            return None

        try:
            if self._embedder_type == "fastembed":
                embeddings = list(embedder.embed([text]))
                vec = np.array(embeddings[0], dtype=np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                return vec.tolist()
            elif self._embedder_type == "sentence_transformers":
                vec = embedder.encode(text, normalize_embeddings=True)
                return np.asarray(vec, dtype=np.float32).tolist()
        except Exception as e:
            print(f"Error encoding text: {e}")
        return None

    def retrieve(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Execute hybrid search: BM25 + Qdrant Dense -> Deduplicate by chunk_id -> Hybrid Score -> Top-K."""
        if not self.chunks and not self.client:
            return []

        candidates: Dict[str, Dict[str, Any]] = {}
        query_vector = self.encode_text(query)

        # 1. Dense retrieval from Qdrant (or precomputed in-memory vectors)
        if query_vector is not None and self.client is not None:
            try:
                dense_points = []
                if hasattr(self.client, "query_points"):
                    res = self.client.query_points(
                        collection_name=COLLECTION_NAME,
                        query=query_vector,
                        limit=15,
                        with_payload=True,
                        with_vectors=False,
                    )
                    dense_points = res.points
                elif hasattr(self.client, "search"):
                    dense_points = self.client.search(
                        collection_name=COLLECTION_NAME,
                        query_vector=query_vector,
                        limit=15,
                    )

                for p in dense_points:
                    payload = dict(p.payload or {})
                    text = payload.get("text", "")
                    if not text:
                        continue
                    key = _chunk_key(payload)
                    candidates[key] = {
                        "chunk_id": payload.get("chunk_id"),
                        "section": payload.get("section", ""),
                        "text": text,
                        "source": payload.get("source", "sebi_rbi_docs"),
                        "page": payload.get("page", 1),
                        "dense_score": float(p.score),
                        "sparse_score": 0.0,
                    }
            except Exception as e:
                print(f"Dense Qdrant search failed, falling back: {e}")
        elif query_vector is not None and self.chunks and self._vectors_by_key:
            q_vec = np.asarray(query_vector, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_vec)) or 1.0
            scored = []
            for c in self.chunks:
                key = _chunk_key(c)
                v = self._vectors_by_key.get(key)
                if v is not None:
                    v_norm = float(np.linalg.norm(v)) or 1.0
                    scored.append((float(np.dot(v, q_vec) / (v_norm * q_norm)), key, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            for ds, key, c in scored[:15]:
                candidates[key] = {
                    "chunk_id": c.get("chunk_id"),
                    "section": c.get("section", ""),
                    "text": c.get("text", ""),
                    "source": c.get("source", "sebi_rbi_docs"),
                    "page": c.get("page", 1),
                    "dense_score": ds,
                    "sparse_score": 0.0,
                }

        # 2. Sparse retrieval via BM25 (computed once per query)
        bm25_scores = None
        if self.bm25 and self.chunks:
            tokens = tokenize_for_bm25(query)
            bm25_scores = self.bm25.get_scores(tokens)
            top_sparse_idx = np.argsort(bm25_scores)[::-1][:15]
            for idx in top_sparse_idx:
                score = float(bm25_scores[idx])
                if score <= 0 and len(candidates) >= 5:
                    continue
                c = self.chunks[idx]
                text = c.get("text", "")
                if not text:
                    continue
                key = _chunk_key(c)
                if key in candidates:
                    candidates[key]["sparse_score"] = score
                else:
                    candidates[key] = {
                        "chunk_id": c.get("chunk_id"),
                        "section": c.get("section", ""),
                        "text": text,
                        "source": c.get("source", "sebi_rbi_docs"),
                        "page": c.get("page", 1),
                        "dense_score": 0.0,
                        "sparse_score": score,
                    }

        if not candidates:
            return []

        # 2b. Score every candidate on BOTH signals using cached BM25 array and stored Qdrant vectors
        if bm25_scores is not None:
            for key, item in candidates.items():
                if item["sparse_score"] == 0.0 and key in self._key_to_idx:
                    item["sparse_score"] = float(bm25_scores[self._key_to_idx[key]])

        if query_vector is not None:
            q_arr = np.asarray(query_vector, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_arr))
            for key, item in candidates.items():
                if item["dense_score"] == 0.0 and q_norm > 0:
                    stored_v = self._vectors_by_key.get(key)
                    if stored_v is None:
                        enc = self.encode_text(item["text"])
                        stored_v = np.asarray(enc, dtype=np.float32) if enc is not None else None
                    if stored_v is not None:
                        v_norm = float(np.linalg.norm(stored_v))
                        item["dense_score"] = float(np.dot(stored_v, q_arr) / (v_norm * q_norm)) if v_norm else 0.0

        candidate_list = list(candidates.values())

        # 3. Hybrid scoring (60% dense + 40% sparse)
        max_sparse = max([item["sparse_score"] for item in candidate_list] + [0.0])
        for item in candidate_list:
            norm_sparse = (item["sparse_score"] / max_sparse) if max_sparse > 0 else 0.0
            dense_s = item["dense_score"]
            if query_vector is not None:
                item["rerank_score"] = float(0.60 * dense_s + 0.40 * norm_sparse)
            else:
                item["rerank_score"] = float(norm_sparse)

        candidate_list.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidate_list[:k]
