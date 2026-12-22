import gc
import json
from collections import Counter

import pytest
from langchain_core.documents import Document

import rag_pipeline as rp

QUESTION = "Which function checks the Bearer authorization header?"


def paths(docs):
    return [d.metadata["relative_path"] for d in docs]


# --- splitting -------------------------------------------------------------

def test_every_line_of_a_python_file_is_indexed_once_and_with_its_real_number(tmp_path):
    functions = "\n\n".join(f"@decorated\ndef step_{i}(value):\n    # comment for step {i}\n    return value + {i}" for i in range(40))
    long_method = "    def run(self):\n" + "\n".join(f"        self.value_{i} = {i}" for i in range(200))
    source = (f'"""About this file."""\nimport os\n\n{functions}\n\nLIMIT = 5\n\n\nclass Big:\n    """A big class."""\n'
              f"    size = 1\n\n{long_method}\n\n    size_after = 2\n\n\nprint(LIMIT)\n")
    (tmp_path / "long.py").write_text(source, encoding="utf-8")
    lines = source.split("\n")

    documents = rp.load_repository(tmp_path)
    covered = Counter(n for d in documents for n in range(d.metadata["line_start"], d.metadata["line_end"] + 1))
    assert all(covered[n] == 1 for n, line in enumerate(lines, 1) if line.strip())
    of = {name: [d for d in documents if d.metadata["symbol"] == name] for name in ("long.py", "step_7", "Big", "run")}
    assert ["LIMIT = 5" in d.page_content for d in of["long.py"]] == [False, True, False]
    assert of["step_7"][0].page_content.startswith("@decorated")
    assert ["size" in d.page_content for d in of["Big"]] == [True, True]

    splits = rp.split_documents(documents)
    assert len([s for s in splits if s.metadata["symbol"] == "run"]) > 3
    for split in splits:
        start, end = split.metadata["line_start"], split.metadata["line_end"]
        assert split.page_content.strip() in "\n".join(lines[start - 1:end])


# --- building and rebuilding the index --------------------------------------

@pytest.mark.parametrize("method", ["hybrid", "similarity", "mmr", "bm25"])
def test_a_retriever_keeps_working_after_its_index_goes_out_of_sight(method):
    retriever = rp.select_retriever(method, rp.build_index(rp.DEMO_REPO))
    gc.collect()
    assert retriever.invoke(QUESTION)


def test_a_temporary_index_is_removed_once_nothing_uses_it():
    index = rp.build_index(rp.DEMO_REPO)
    client, name = index.store._client, index.info["collection"]
    assert name in [c.name for c in client.list_collections()]
    del index
    gc.collect()
    assert name not in [c.name for c in client.list_collections()]


def test_index_can_be_rebuilt_while_the_app_is_running(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "billing.py").write_text("def refund_invoice(invoice):\n    return -invoice.total\n", encoding="utf-8")

    rp.ingest()
    assert "src/auth.py" in paths(rp.retrieve_only(QUESTION))
    rp.ingest(other)
    assert set(paths(rp.retrieve_only("How is an invoice refunded?"))) == {"billing.py"}
    rp.ingest()
    assert "src/auth.py" in paths(rp.retrieve_only(QUESTION))


def test_failed_rebuild_keeps_the_old_index(tmp_path, monkeypatch):
    rp.ingest()

    def broken(self, texts):
        raise ConnectionError("model stopped")

    with monkeypatch.context() as patch:
        patch.setattr(rp.LocalEmbeddings, "embed_documents", broken)
        with pytest.raises(ConnectionError):
            rp.ingest()
    assert "src/auth.py" in paths(rp.retrieve_only(QUESTION))


def test_large_repository_is_added_in_several_batches(tmp_path):
    (tmp_path / "notes.txt").write_text("\n\n".join(f"note {i} " + "x" * 900 for i in range(6000 // 8)), encoding="utf-8")
    index = rp.build_index(tmp_path)
    assert index.info["chunk_count"] == len(index.store.get(include=[])["ids"]) > rp.ADD_BATCH_SIZE


def test_chunk_limit_is_enforced():
    with pytest.raises(ValueError, match="limit here is 5"):
        rp.build_index(rp.DEMO_REPO, max_chunks=5)


def test_missing_index_gives_a_clear_error():
    with pytest.raises(rp.IndexNotBuiltError, match="python ingest.py"):
        rp.retrieve_only(QUESTION)


# --- retrieval ---------------------------------------------------------------

def test_code_tokens_split_identifiers():
    assert rp.code_tokens("validate_bearer_header") == ["validate_bearer_header", "validate", "bearer", "header"]
    assert rp.code_tokens("getUserHTTPToken") == ["getuserhttptoken", "get", "user", "http", "token"]
    assert rp.code_tokens("How are the passwords verified?") == ["password", "verified"]


@pytest.mark.parametrize("method", ["hybrid", "bm25", "similarity", "mmr"])
def test_every_method_returns_at_most_top_k(demo_index, method):
    docs = rp.retrieve_only(QUESTION, method, demo_index)
    assert 0 < len(docs) <= rp.TOP_K
    assert "src/auth.py" in paths(docs)


def test_unknown_method_is_rejected(demo_index):
    with pytest.raises(ValueError, match="hybird"):
        rp.retrieve_only(QUESTION, "hybird", demo_index)


# --- answering -----------------------------------------------------------------

def test_answer_without_a_language_model_lists_evidence(demo_index):
    answer, docs = rp.ask(QUESTION, index=demo_index)
    assert "No language model" in answer.answer
    assert answer.source_references == [rp.line_label(d) for d in docs]
    assert answer.unverified_references == []


def test_full_run_through_the_ollama_classes(fake_ollama):
    rp.ingest()
    assert rp.index_info()["embedding_provider"] == "ollama"
    answer, docs = rp.ask("Users are logged out after 30 minutes. What should I check for JWT expiry?")

    assert answer.answer.startswith("Tokens expire after 30 minutes")
    assert "docs/troubleshooting.md" in paths(docs)
    prompt = str(fake_ollama["prompts"][-1])
    assert "PATH: docs/troubleshooting.md" in prompt and "logged out" in prompt
    # The made-up file is taken out of the sources and reported separately.
    assert answer.source_references == ["docs/troubleshooting.md"]
    assert answer.unverified_references == ["src/imaginary.py lines 1-5"]


@pytest.mark.parametrize("reference, trusted", [
    ("src/auth.py", True),
    ("auth.py:17-20", True),
    ("src/auth.py, validate_bearer_header (lines 17-20)", True),
    ("validate_bearer_header", True),
    ("src/config.py", True),  # Not retrieved, but the retrieved code mentions it.
    ("src/auth.py and src/missing.py", False),
    ("oauth.py", False),
    ("make_coffee", False),
])
def test_source_check(reference, trusted):
    doc = Document(page_content="# limits are set in src/config.py", metadata={"relative_path": "src/auth.py", "symbol": "validate_bearer_header"})
    answer = rp.RepoSageResponse(answer="", observed_evidence=[], likely_causes=[], recommended_steps=[],
                                 source_references=[reference], information_gap=False)
    checked = rp.check_sources({"question": "", "context": [doc], "answer": answer})["answer"]
    assert (checked.source_references == [reference]) is trusted
    assert (checked.unverified_references == [reference]) is not trusted


# --- evaluation ------------------------------------------------------------------

def test_evaluation_scores_every_question(demo_index):
    results = rp.evaluate_retrieval("hybrid", demo_index)
    assert len(results) == 20
    assert results["symbol_hit"].notna().sum() == 6  # Only labelled questions count.
    assert results["source_hit"].mean() >= 0.7


def test_evaluation_does_not_hide_errors(demo_index, monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("model stopped")

    monkeypatch.setattr(rp.BM25Retriever, "invoke", broken)
    with pytest.raises(ConnectionError):
        rp.evaluate_retrieval("hybrid", demo_index)


def test_notebook_answers_name_the_cell(tmp_path):
    cells = [{"cell_type": "code", "source": "import pandas"}, {"cell_type": "code", "source": "model.fit(X_train, y_train)"}]
    (tmp_path / "churn.ipynb").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    answer, _ = rp.ask("Where is the model fit on X_train?", index=rp.build_index(tmp_path))
    assert answer.source_references[0] == "churn.ipynb cell 2, lines 1-1"
