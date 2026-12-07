"""Tiny vector store - brute-force cosine similarity, plus an exact-name boost.

Pure semantic search alone often misses exact symbol names (e.g. query
"login function" vs stored name "authenticate_user"). Boosting chunks whose
function/class name literally appears in the query is a cheap stand-in for
real hybrid (BM25 + vector) search.
"""
import os

import numpy as np

from repo_mind.paths import get_last, index_path, list_repos

NAME_MATCH_BOOST = 0.15


class VectorStore:
    def __init__(self, repo: str = None):
        repo = repo or get_last()
        if not repo:
            raise FileNotFoundError("No index found. Run `python cli.py index <repo>` first.")
        path = index_path(repo)
        if not os.path.exists(path):
            available = ", ".join(list_repos()) or "(none)"
            raise FileNotFoundError(f"No index for '{repo}'. Indexed repos: {available}")
        data = np.load(path, allow_pickle=True)
        self.embeddings = data["embeddings"]
        self.chunks = data["chunks"]
        self.paths = data["paths"]
        self.names = data["names"]
        self.kinds = data["kinds"]
        self.start_lines = data["start_lines"]
        self.end_lines = data["end_lines"]

    def search(self, query: str, query_embedding: np.ndarray, top_k: int = 5):
        scores = self.embeddings @ query_embedding

        query_lower = query.lower()
        for i, name in enumerate(self.names):
            if name and name.lower() in query_lower:
                scores[i] += NAME_MATCH_BOOST

        top_idx = np.argsort(scores)[::-1][:top_k]
        return [
            {
                "chunk": self.chunks[i],
                "path": self.paths[i],
                "name": self.names[i],
                "kind": self.kinds[i],
                "start_line": int(self.start_lines[i]),
                "end_line": int(self.end_lines[i]),
                "score": float(scores[i]),
            }
            for i in top_idx
        ]
