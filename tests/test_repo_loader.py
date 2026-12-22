import json
from pathlib import Path

from repo_loader import load_repository, list_python_symbols, should_index

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "dataset" / "knowledge_base" / "demo_repo"


def test_demo_repository_loads_documents():
    docs = load_repository(DEMO)
    assert len(docs) >= 8
    paths = {d.metadata.get("relative_path") for d in docs}
    assert "src/auth.py" in paths
    assert "logs/app.log" in paths


def test_python_ast_symbols_are_created():
    docs = load_repository(DEMO)
    symbols = {d.metadata.get("symbol") for d in docs}
    assert "create_access_token" in symbols
    assert "validate_bearer_header" in symbols


def test_symbol_inspector():
    symbols = list_python_symbols(DEMO, "src/auth.py")
    names = {item["name"] for item in symbols}
    assert "create_access_token" in names


def test_secret_filename_is_skipped(tmp_path):
    secret = tmp_path / ".env"
    secret.write_text("SECRET=value", encoding="utf-8")
    assert should_index(secret) is False


def load_paths(folder):
    return {d.metadata["relative_path"] for d in load_repository(folder)}


def test_repository_inside_a_folder_named_build_is_indexed(tmp_path):
    repo = tmp_path / "build" / "my-project"
    (repo / "node_modules").mkdir(parents=True)
    (repo / "main.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "node_modules" / "lib.js").write_text("var x\n", encoding="utf-8")
    assert load_paths(repo) == {"main.py"}


def test_secrets_are_skipped(tmp_path):
    (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".env.txt").write_text("TOKEN=abc\n", encoding="utf-8")
    (tmp_path / "secrets.toml").write_text("token = 'abc'\n", encoding="utf-8")
    (tmp_path / "deploy.txt").write_text("-----BEGIN PRIVATE KEY-----\nabc\n", encoding="utf-8")
    assert load_paths(tmp_path) == {"main.py"}


def test_decorators_belong_to_their_function(tmp_path):
    (tmp_path / "web.py").write_text('import app\n\n@app.get("/profile")\ndef show():\n    return 1\n', encoding="utf-8")
    symbol = next(d for d in load_repository(tmp_path) if d.metadata.get("symbol") == "show")
    assert symbol.page_content.startswith('@app.get("/profile")')
    assert (symbol.metadata["line_start"], symbol.metadata["line_end"]) == (3, 5)


def test_broken_python_is_still_searchable(tmp_path):
    (tmp_path / "broken.py").write_text("def oops(:\n", encoding="utf-8")
    assert load_paths(tmp_path) == {"broken.py"}


def test_notebook_cells_are_indexed_without_their_outputs(tmp_path):
    cells = [
        {"cell_type": "markdown", "source": ["# Churn model\n", "Predict who leaves."]},
        {"cell_type": "code", "source": "model.fit(X_train, y_train)", "outputs": [{"text": "customer 1234 private"}]},
        {"cell_type": "code", "source": ""},
    ]
    (tmp_path / "churn.ipynb").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    (tmp_path / "damaged.ipynb").write_text("{not json", encoding="utf-8")

    docs = load_repository(tmp_path)
    assert [(d.metadata["cell"], d.metadata["symbol_type"]) for d in docs] == [(1, "markdown cell"), (2, "code cell")]
    assert docs[0].page_content == "# Churn model\nPredict who leaves."
    assert "private" not in str(docs)
