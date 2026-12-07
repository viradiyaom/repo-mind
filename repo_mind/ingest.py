"""Walk a repo, chunk every source file, embed chunks, save the index."""
import os
import subprocess

import numpy as np
from sentence_transformers import SentenceTransformer

from repo_mind.chunker import chunk_file
from repo_mind.paths import index_path, repo_name_from_source, set_last

REPO_CACHE = os.path.join(os.path.dirname(__file__), "..", "_repo_cache")
MODEL_NAME = "all-MiniLM-L6-v2"

SOURCE_EXTENSIONS = {".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".java", ".rb", ".c", ".cpp", ".h"}
SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build", "_repo_cache"}


def resolve_repo(source: str) -> str:
    if source.startswith("http://") or source.startswith("https://") or source.endswith(".git"):
        name = repo_name_from_source(source)
        target = os.path.join(REPO_CACHE, name)
        if not os.path.exists(target):
            os.makedirs(REPO_CACHE, exist_ok=True)
            subprocess.run(["git", "clone", "--depth", "1", source, target], check=True)
        return target
    return os.path.abspath(os.path.expanduser(source))


def collect_files(root: str):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            if os.path.splitext(fname)[1] in SOURCE_EXTENSIONS:
                yield os.path.join(dirpath, fname)


def ingest(source: str):
    root = resolve_repo(source)
    repo_name = repo_name_from_source(source) if "://" in source or source.endswith(".git") else os.path.basename(root)
    model = SentenceTransformer(MODEL_NAME)

    all_chunks, all_meta = [], []
    for filepath in collect_files(root):
        try:
            with open(filepath, "r", errors="ignore") as f:
                text = f.read()
        except OSError:
            continue
        rel_path = os.path.relpath(filepath, root)
        for chunk in chunk_file(rel_path, text):
            if chunk["text"].strip():
                all_chunks.append(chunk["text"])
                all_meta.append(chunk)

    if not all_chunks:
        print(f"No source files found under {root}")
        return

    print(f"Chunked {len(all_chunks)} functions/classes/blocks from {root}")
    embeddings = model.encode(all_chunks, normalize_embeddings=True, show_progress_bar=True)

    path = index_path(repo_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(
        path,
        embeddings=embeddings,
        chunks=np.array(all_chunks, dtype=object),
        paths=np.array([m["path"] for m in all_meta], dtype=object),
        names=np.array([m["name"] or "" for m in all_meta], dtype=object),
        kinds=np.array([m["kind"] for m in all_meta], dtype=object),
        start_lines=np.array([m["start_line"] for m in all_meta]),
        end_lines=np.array([m["end_line"] for m in all_meta]),
    )
    set_last(repo_name)
    print(f"Saved index -> {path} (repo name: {repo_name})")
