"""Entry point.

  python cli.py index <repo-path-or-git-url>
  python cli.py ask "your question" [repo_name]
  python cli.py chat [repo_name]
  python cli.py repos
"""
import sys

from repo_mind.ingest import ingest
from repo_mind.paths import get_last, list_repos
from repo_mind.query import ask, chat

USAGE = (
    'Usage:\n'
    '  python cli.py index <repo-path-or-git-url>\n'
    '  python cli.py ask "your question" [repo_name]\n'
    '  python cli.py chat [repo_name]\n'
    '  python cli.py repos'
)


def print_repos():
    repos = list_repos()
    if not repos:
        print("No repos indexed yet. Run `python cli.py index <repo>` first.")
        return
    last = get_last()
    for name in repos:
        marker = " (last used)" if name == last else ""
        print(f"{name}{marker}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("index", "ask", "chat", "repos"):
        print(USAGE)
        sys.exit(1)

    command = sys.argv[1]
    if command == "index":
        if len(sys.argv) < 3:
            print("Usage: python cli.py index <repo-path-or-git-url>")
            sys.exit(1)
        ingest(sys.argv[2])
    elif command == "ask":
        if len(sys.argv) < 3:
            print('Usage: python cli.py ask "your question" [repo_name]')
            sys.exit(1)
        repo = sys.argv[3] if len(sys.argv) > 3 else None
        ask(sys.argv[2], repo=repo)
    elif command == "chat":
        repo = sys.argv[2] if len(sys.argv) > 2 else None
        chat(repo=repo)
    elif command == "repos":
        print_repos()


if __name__ == "__main__":
    main()
