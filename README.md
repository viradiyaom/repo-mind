# Repo Mind

Ask questions about any codebase in plain English and get answers that cite
the actual code by file and line.

## What we built

A command-line RAG (Retrieval-Augmented Generation) tool. It reads a local
folder or git repo, splits the code into functions and classes, finds the ones
relevant to your question, and has an LLM answer from only those.

```mermaid
flowchart LR
    subgraph INDEX["1. Index (once per repo)"]
        direction TB
        A["Folder or git URL"] --> B["Chunk into<br/>functions and classes"] --> C["Embed each chunk"] --> D[("indexes/repo.npz")]
    end

    subgraph ASK["2. Ask (every question)"]
        direction TB
        Q["Your question"] --> E["Embed question"] --> F["Vector search<br/>+ name boost<br/>top 20"] --> G["Rerank<br/>top 5"] --> H["Prompt with code"] --> L{"LLM_PROVIDER"}
        L --> O["OpenRouter"]
        L --> N["Anthropic"]
        O --> R["Answer + file:line sources"]
        N --> R
    end

    INDEX -. index searched by .-> ASK
```

No LangChain and no database server: Python, `numpy`,
`sentence-transformers`, `tree-sitter`, and OpenRouter or Anthropic.

## Demo

Indexing a folder, asking one question, then a follow-up in chat mode.

![Terminal: indexing doc-analyser, a cited answer about how PDFs are read, and a two-turn chat](assets/demo.png)

## Features

- **Cited answers**: every source is listed as `file:start-end`.
- **Code-aware chunking**: whole functions and classes, not arbitrary slices.
- **Two-stage search**: fast vector search, then a cross-encoder rerank.
- **Name boost**: mentioning a function or class by name ranks it higher.
- **Chat mode**: follow-up questions such as "what does it return?"
- **Many repos**: one index per repo, switch by name.
- **Local or git**: point it at a folder or a git URL.
- **Two LLM providers**: OpenRouter (free models) or Anthropic Claude,
  switched without touching code.
- **Local search**: chunking, embedding and ranking run on your machine.

Languages: Python, JavaScript, TypeScript (incl. JSX/TSX), Go, Java, Ruby,
C, C++.

## Quick start

Tested with Python 3.9. The first run downloads two small models, so it needs
internet.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export OPENROUTER_API_KEY=sk-or-...    # free key: openrouter.ai/keys
# or
export ANTHROPIC_API_KEY=sk-ant-...    # paid key: platform.claude.com

python cli.py index /path/to/your/repo
python cli.py ask "Where is authentication implemented?"
```

### Example: a local folder

The repo name is the folder name, here `doc-analyser`.

```bash
python cli.py index ../doc-analyser
python cli.py ask "How are PDF files read?" doc-analyser
python cli.py chat doc-analyser
```

### Example: a git repo

The repo name comes from the URL, here `click`.

```bash
python cli.py index https://github.com/pallets/click.git
python cli.py ask "How are command options parsed?" click
python cli.py repos      # shows click and doc-analyser
```

If you move the project folder, rebuild the environment with
`python3 -m venv --clear .venv` and install again.

## How to use

| Command                                   | What it does                         |
| ----------------------------------------- | ------------------------------------ |
| `python cli.py index <folder-or-git-url>` | Index a repo and make it the default |
| `python cli.py repos`                     | List indexed repos                   |
| `python cli.py ask "question" [repo]`     | One question, one answer             |
| `python cli.py chat [repo]`               | Multi-turn chat; `exit` to quit      |

`[repo]` is a name from `repos`. Without it, the last indexed repo is used.

Run `index` again after the code changes. For a git URL, delete
`_repo_cache/<name>` first, because the existing clone is reused.

### How chat mode works

```mermaid
flowchart LR
    Q["New question"] --> S["Search code using<br/>previous + new question"] --> P["Prompt:<br/>past turns + new code<br/>+ new question"] --> L["LLM"] --> A["Answer + sources"]
    A --> H[("History<br/>questions and answers")]
    H -. next turn .-> P
```

History holds only questions and answers, not retrieved code. It is cleared
when you exit.

### Choosing the LLM provider

With one API key set, that provider is used. With both, OpenRouter is the
default.

```bash
LLM_PROVIDER=anthropic python cli.py ask "What does ingest do?"   # one command
export LLM_PROVIDER=anthropic                                     # whole session
export LLM_PROVIDER=openrouter                                    # switch back
```

| Variable           | Purpose                       | Default                                  |
| ------------------ | ----------------------------- | ---------------------------------------- |
| `LLM_PROVIDER`     | `openrouter` or `anthropic`   | by API key                               |
| `OPENROUTER_MODEL` | OpenRouter model              | `nvidia/nemotron-3-ultra-550b-a55b:free` |
| `ANTHROPIC_MODEL`  | Claude model (paid per token) | `claude-opus-5-5`                        |

Free models can return `429` (rate limited). Retry, or pick another model or
provider.

**Privacy:** your question and the retrieved code are sent to the active
provider. Free models may log prompts, so do not use them on private code.

## How it works

| Step   | File                           | Detail                                                                  |
| ------ | ------------------------------ | ----------------------------------------------------------------------- |
| Chunk  | `repo_mind/chunker.py`         | `ast` for Python, `tree-sitter` for others, 60-line windows as fallback |
| Index  | `repo_mind/ingest.py`          | Embeds chunks with `all-MiniLM-L6-v2`, saves `indexes/<repo>.npz`       |
| Search | `repo_mind/store.py`           | Cosine similarity plus exact-name boost                                 |
| Rerank | `repo_mind/reranker.py`        | `ms-marco-MiniLM-L-6-v2` keeps the best 5 of 20                         |
| Answer | `repo_mind/query.py`           | Builds the grounded prompt; `ask` and `chat`                            |
| LLM    | `repo_mind/llm.py`             | Provider selection and API calls                                        |
| CLI    | `cli.py`, `repo_mind/paths.py` | Commands and per-repo index tracking                                    |

Check provider switching with `python test_llm.py`.

## Limitations

- Code outside functions and classes (imports, constants, JS/TS arrow
  functions) is skipped if the file has at least one function or class.
- C/C++ function names are not extracted, so the name boost skips them.
- Long functions are truncated by the embedding model during vector search.
- Two repos with the same folder name share one index.
