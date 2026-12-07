"""Code-aware chunking: split by function/class, not by character count.

Python uses the stdlib `ast` module (exact, no dependency). Other languages
use tree-sitter grammars (JS/TS/Go/Java/Ruby/C/C++) so a function body is
never cut mid-way there either. Anything without a grammar falls back to a
line-count chunker.
"""
import ast
import os

FALLBACK_CHUNK_LINES = 60
FALLBACK_OVERLAP_LINES = 10

# tree-sitter language name + the node types that count as a "chunk unit" per language
TREE_SITTER_LANGS = {
    ".js": ("javascript", {"function_declaration", "method_definition", "class_declaration"}),
    ".jsx": ("javascript", {"function_declaration", "method_definition", "class_declaration"}),
    ".ts": ("typescript", {"function_declaration", "method_definition", "class_declaration"}),
    ".tsx": ("tsx", {"function_declaration", "method_definition", "class_declaration"}),
    ".go": ("go", {"function_declaration", "method_declaration"}),
    ".java": ("java", {"method_declaration", "class_declaration", "interface_declaration"}),
    ".rb": ("ruby", {"method", "class", "module"}),
    ".c": ("c", {"function_definition", "struct_specifier"}),
    ".cpp": ("cpp", {"function_definition", "class_specifier", "struct_specifier"}),
    ".h": ("cpp", {"function_definition", "class_specifier", "struct_specifier"}),
}

_parsers = {}  # lang name -> parser, loaded lazily


def _get_parser(lang_name):
    if lang_name not in _parsers:
        from tree_sitter_languages import get_parser
        _parsers[lang_name] = get_parser(lang_name)
    return _parsers[lang_name]


def _node_name(node, source_bytes):
    for child in node.children:
        if child.type in ("identifier", "property_identifier", "type_identifier"):
            return source_bytes[child.start_byte:child.end_byte].decode(errors="ignore")
    return None


def chunk_python(source: str, path: str):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunk_generic(source, path)

    chunks = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            segment = ast.get_source_segment(source, node)
            if segment:
                chunks.append({
                    "text": segment,
                    "path": path,
                    "name": node.name,
                    "kind": type(node).__name__,
                    "start_line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno),
                })
    if not chunks:
        return chunk_generic(source, path)
    return chunks


def chunk_tree_sitter(source: str, path: str, lang_name: str, node_types: set):
    try:
        parser = _get_parser(lang_name)
    except Exception:
        return chunk_generic(source, path)

    source_bytes = source.encode()
    tree = parser.parse(source_bytes)

    chunks = []

    def walk(node):
        if node.type in node_types:
            text = source_bytes[node.start_byte:node.end_byte].decode(errors="ignore")
            if text.strip():
                chunks.append({
                    "text": text,
                    "path": path,
                    "name": _node_name(node, source_bytes),
                    "kind": node.type,
                    "start_line": node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                })
                return  # don't descend into an already-captured unit's nested functions
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    if not chunks:
        return chunk_generic(source, path)
    return chunks


def chunk_generic(source: str, path: str):
    lines = source.splitlines()
    chunks = []
    start = 0
    while start < len(lines):
        end = start + FALLBACK_CHUNK_LINES
        segment_lines = lines[start:end]
        text = "\n".join(segment_lines)
        if text.strip():
            chunks.append({
                "text": text,
                "path": path,
                "name": None,
                "kind": "block",
                "start_line": start + 1,
                "end_line": min(end, len(lines)),
            })
        start += FALLBACK_CHUNK_LINES - FALLBACK_OVERLAP_LINES
    return chunks


def chunk_file(path: str, source: str):
    ext = os.path.splitext(path)[1]
    if ext == ".py":
        return chunk_python(source, path)
    if ext in TREE_SITTER_LANGS:
        lang_name, node_types = TREE_SITTER_LANGS[ext]
        return chunk_tree_sitter(source, path, lang_name, node_types)
    return chunk_generic(source, path)
