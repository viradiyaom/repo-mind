"""Rerank a wide set of vector-search candidates with a cross-encoder.

Vector similarity (query vector vs chunk vector, computed independently) is
cheap but approximate. A cross-encoder reads the query and a candidate
chunk TOGETHER in one forward pass, so it judges relevance directly instead
of via two separate embeddings - slower per-pair, so it only runs on the
top N candidates from vector search, not the whole index.
"""
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model = None


def get_reranker():
    global _model
    if _model is None:
        _model = CrossEncoder(MODEL_NAME)
    return _model


def rerank(query: str, results: list, top_k: int) -> list:
    if len(results) <= top_k:
        return results
    pairs = [(query, r["chunk"]) for r in results]
    scores = get_reranker().predict(pairs)
    for r, s in zip(results, scores):
        r["rerank_score"] = float(s)
    return sorted(results, key=lambda r: r["rerank_score"], reverse=True)[:top_k]
