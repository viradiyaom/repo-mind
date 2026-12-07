"""Named indexes, one .npz per indexed repo, so you can switch between them."""
import os

INDEX_DIR = os.path.join(os.path.dirname(__file__), "..", "indexes")
LAST_FILE = os.path.join(INDEX_DIR, "_last.txt")


def repo_name_from_source(source: str) -> str:
    name = source.rstrip("/").rsplit("/", 1)[-1]
    if name.endswith(".git"):
        name = name[:-len(".git")]
    return name


def index_path(name: str) -> str:
    return os.path.join(INDEX_DIR, f"{name}.npz")


def set_last(name: str):
    os.makedirs(INDEX_DIR, exist_ok=True)
    with open(LAST_FILE, "w") as f:
        f.write(name)


def get_last() -> str:
    if os.path.exists(LAST_FILE):
        with open(LAST_FILE) as f:
            return f.read().strip()
    return None


def list_repos() -> list:
    if not os.path.isdir(INDEX_DIR):
        return []
    return sorted(
        f[:-len(".npz")] for f in os.listdir(INDEX_DIR) if f.endswith(".npz")
    )
