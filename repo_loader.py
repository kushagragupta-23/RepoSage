from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Iterator

from langchain_core.documents import Document

CODE_SUFFIXES = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".c", ".h",
    ".cpp", ".hpp", ".cs", ".rb", ".php", ".kt", ".swift", ".scala",
}
TEXT_SUFFIXES = {
    ".md", ".rst", ".txt", ".log", ".sql", ".json", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".sh", ".ps1", ".html", ".css",
}
SUPPORTED_SUFFIXES = CODE_SUFFIXES | TEXT_SUFFIXES

SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "dist", "build", "__pycache__",
    ".idea", ".vscode", ".pytest_cache", ".mypy_cache", "chroma_db",
}

SKIP_FILENAMES = {
    "id_rsa", "id_ed25519", "credentials.json", "service-account.json",
    "secrets.json", "secrets.toml", "secrets.yaml", "secrets.yml", "secrets.ini",
    # Lock files are huge and never answer a question about the code.
    "package-lock.json", "pnpm-lock.yaml",
}
PRIVATE_KEY_MARKER = "PRIVATE KEY-----"
MAX_FILE_BYTES = 750_000


def _safe_relative(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.name


def _base_metadata(path: Path, repo_root: Path) -> dict:
    return {
        "source": path.name,
        "relative_path": _safe_relative(path, repo_root),
        "category": path.parent.name,
        "suffix": path.suffix.lower(),
        "document_type": "code" if path.suffix.lower() in CODE_SUFFIXES else "documentation",
    }


def _first_line(node: ast.AST) -> int:
    """First line of a function/class, including decorators such as @app.get("/profile")."""
    return min([node.lineno, *(d.lineno for d in node.decorator_list)])


def python_symbol_documents(text: str, base: dict) -> list[Document]:
    """Project-specific addition: create class/function units with AST while retaining the full file."""
    docs = [Document(page_content=text, metadata={**base, "symbol_type": "file", "symbol": base["source"], "line_start": 1})]
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return docs  # Broken Python is still searchable as plain text.

    # split("\n") and not splitlines(): ast only counts \n as a new line.
    lines = text.split("\n")
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        start, end = _first_line(node), node.end_lineno
        docs.append(Document(
            page_content="\n".join(lines[start - 1:end]),
            metadata={
                **base,
                "symbol_type": type(node).__name__,
                "symbol": node.name,
                "line_start": start,
                "line_end": end,
            },
        ))
    return docs


def should_index(path: Path, repo_root: Path | None = None) -> bool:
    name = path.name.lower()
    if name in SKIP_FILENAMES or name == ".env" or name.startswith(".env."):
        return False
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        return False
    # Look only at folders inside the repository. Its own location, for example
    # C:\build\my-project, must not cause every file to be skipped.
    parts = path.relative_to(repo_root).parts if repo_root else path.parts
    if any(part in SKIP_DIRS for part in parts):
        return False
    try:
        return path.stat().st_size <= MAX_FILE_BYTES
    except OSError:
        return False


def _iter_files(repo_root: Path) -> Iterator[Path]:
    """Walk the repository in a stable order without entering skipped folders."""
    for folder, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for filename in sorted(filenames):
            path = Path(folder) / filename
            # A symlink could point at a private file outside the repository.
            if path.is_file() and repo_root in path.resolve().parents:
                yield path


def load_repository(repo_path: str | Path) -> list[Document]:
    repo_root = Path(repo_path).expanduser().resolve()
    if not repo_root.is_dir():
        raise ValueError(f"Repository path does not exist or is not a directory: {repo_root}")

    docs: list[Document] = []
    for path in _iter_files(repo_root):
        if not should_index(path, repo_root):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not text.strip() or PRIVATE_KEY_MARKER in text:
            continue
        base = _base_metadata(path, repo_root)
        if path.suffix.lower() == ".py":
            docs.extend(python_symbol_documents(text, base))
        else:
            docs.append(Document(page_content=text, metadata={**base, "line_start": 1}))
    return docs


def list_python_symbols(repo_path: str | Path, relative_path: str) -> list[dict]:
    repo_root = Path(repo_path).expanduser().resolve()
    path = (repo_root / relative_path).resolve()
    if repo_root not in path.parents:
        raise ValueError("Path must stay inside the indexed repository")
    text = path.read_text(encoding="utf-8", errors="ignore")
    out = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.append({
                "name": node.name,
                "type": type(node).__name__,
                "line_start": _first_line(node),
                "line_end": node.end_lineno,
            })
    return sorted(out, key=lambda x: (x["line_start"], x["name"]))
