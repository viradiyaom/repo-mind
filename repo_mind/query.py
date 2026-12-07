"""Embed query, retrieve + rerank code chunks, build grounded prompt, call LLM."""
import contextlib
import itertools
import os
import sys
import threading
import time

from sentence_transformers import SentenceTransformer

from repo_mind.llm import call_llm
from repo_mind.reranker import rerank
from repo_mind.store import VectorStore

MODEL_NAME = "all-MiniLM-L6-v2"

RETRIEVE_CANDIDATES = 20  # wide net for vector search
FINAL_TOP_K = 5  # kept after reranking

_embed_model = None


@contextlib.contextmanager
def spinner(msg="Processing"):
    done = threading.Event()

    def spin():
        for c in itertools.cycle("|/-\\"):
            if done.is_set():
                break
            sys.stderr.write(f"\r\033[2m{c} {msg}...\033[0m")
            sys.stderr.flush()
            time.sleep(0.1)

    t = threading.Thread(target=spin, daemon=True)
    t.start()
    try:
        yield
    finally:
        done.set()
        t.join()
        sys.stderr.write("\r\033[K")


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(MODEL_NAME)
    return _embed_model


def retrieve(store: VectorStore, retrieval_query: str, top_k: int = FINAL_TOP_K):
    query_embedding = get_embed_model().encode(retrieval_query, normalize_embeddings=True)
    candidates = store.search(retrieval_query, query_embedding, top_k=RETRIEVE_CANDIDATES)
    return rerank(retrieval_query, candidates, top_k=top_k)


def build_prompt(question: str, results: list) -> str:
    context = "\n\n".join(
        f"[{i+1}] {r['path']}:{r['start_line']}-{r['end_line']} ({r['kind']} {r['name']})\n"
        f"```\n{r['chunk']}\n```"
        for i, r in enumerate(results)
    )
    return (
        "You are a code assistant. Answer the question using ONLY the code below. "
        "Cite sources using [1], [2] etc. If the answer isn't in the context, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def print_sources(results: list):
    print("\n--- Sources ---")
    for i, r in enumerate(results):
        rerank_note = f" rerank={r['rerank_score']:.3f}" if "rerank_score" in r else ""
        print(f"[{i+1}] {r['path']}:{r['start_line']}-{r['end_line']} ({r['kind']} {r['name']}) "
              f"score={r['score']:.3f}{rerank_note}")


def ask(question: str, repo: str = None):
    store = VectorStore(repo)
    with spinner():
        results = retrieve(store, question)
        prompt = build_prompt(question, results)
        answer = call_llm([{"role": "user", "content": prompt}])

    print("\n--- Answer ---")
    print(answer)
    print_sources(results)


def chat(repo: str = None):
    store = VectorStore(repo)
    history = []  # plain {role, content} turns, no retrieved context stored here
    last_question = None

    print("Code chat started. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("\001\033[1;36m\002you>\001\033[0m\002 ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break

        # carry the previous question into the retrieval query so pronouns
        # ("what does it return?") have a chance of resolving to the right code
        retrieval_query = f"{last_question} {question}" if last_question else question
        with spinner():
            results = retrieve(store, retrieval_query)
            prompt = build_prompt(question, results)
            messages = history + [{"role": "user", "content": prompt}]
            answer = call_llm(messages)

        print(f"\n\033[1;33massistant>\033[0m \033[33m{answer}\033[0m")
        print_sources(results)
        print()

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
        last_question = question
