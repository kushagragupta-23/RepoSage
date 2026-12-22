import csv
import json
import sys

import pandas as pd
import pytest

import evaluate
import evaluate_answers as ea
import rag_pipeline as rp
from repo_loader import load_repository

CASES = json.loads((ea.EVALUATION_DIR / "answer_questions.json").read_text(encoding="utf-8"))


def make_answer(text, gap=False, sources=("src/config.py",), unverified=()):
    return rp.CheckedResponse(answer=text, observed_evidence=[], likely_causes=[], recommended_steps=[],
                              source_references=list(sources), unverified_references=list(unverified), information_gap=gap)


def test_every_expected_fact_is_in_the_files_named_as_its_source():
    texts = {}
    for doc in load_repository(rp.DEMO_REPO):
        path = doc.metadata["relative_path"]
        texts[path] = texts.get(path, "") + "\n" + doc.page_content
    for case in CASES:
        evidence = " ".join(texts[path] for path in case["source"].split("|") if path)
        for wordings in case["facts"]:
            assert ea.contains_fact(evidence, wordings), (case["id"], wordings)


def test_facts_match_whole_words_only():
    assert ea.contains_fact("The default is `5` connections.", ["5"])
    assert not ea.contains_fact("The default is 50 connections.", ["5"])
    assert ea.contains_fact("Set **DB_POOL_SIZE** first", ["db_pool_size"])


def test_scoring_right_wrong_and_unanswerable():
    case = next(c for c in CASES if c["id"] == "A04")
    good = ea.score_answer(case, make_answer("It is 5. Change it with DB_POOL_SIZE."), [])
    half = ea.score_answer(case, make_answer("It is 5.", unverified=["src/made_up.py"]), [])
    assert (good["facts_found"], good["right_about_gap"], good["sources_in_evidence"]) == (1.0, True, 1.0)
    assert (half["facts_found"], half["sources_in_evidence"]) == (0.5, 0.5)

    impossible = next(c for c in CASES if not c["facts"])
    assert ea.score_answer(impossible, make_answer("The evidence does not say.", gap=True), [])["right_about_gap"]
    assert not ea.score_answer(impossible, make_answer("It runs in eu-west-1."), [])["right_about_gap"]


def test_full_answer_evaluation_saves_a_score(fake_ollama, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["evaluate_answers.py"])
    (tmp_path / "answer_questions.json").write_text(json.dumps(CASES), encoding="utf-8")
    monkeypatch.setattr(ea, "EVALUATION_DIR", tmp_path)
    ea.main()
    summary = json.loads((tmp_path / "answer_summary.json").read_text(encoding="utf-8"))
    assert summary["questions"] == len(CASES)
    # The stand-in always gives the same confident answer, so it never admits a gap.
    assert summary["answered_when_possible"] == 1.0
    assert summary["admitted_gap_when_needed"] == 0.0


def test_partial_answer_evaluation_saves_nothing(fake_ollama, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["evaluate_answers.py"])
    (tmp_path / "answer_questions.json").write_text(json.dumps(CASES[:2]), encoding="utf-8")
    monkeypatch.setattr(ea, "EVALUATION_DIR", tmp_path)
    monkeypatch.setattr(rp, "ask_with_steps", lambda *args: (_ for _ in ()).throw(ConnectionError("limit reached")))
    with pytest.raises(SystemExit, match="No score was saved"):
        ea.main()
    assert not (tmp_path / "answer_summary.json").exists()


def test_flask_questions_are_complete():
    with (ea.EVALUATION_DIR / "flask_questions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 50
    assert {row["kind"] for row in rows} == {"name", "meaning", "docs"}
    assert all(row["expected_source"] for row in rows)


def test_open_source_questions_are_complete():
    with (ea.EVALUATION_DIR / "open_source_questions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 82
    assert {row["project"] for row in rows} == set(evaluate.PROJECTS)
    assert all(row["question"] and row["expected_source"] for row in rows)


def test_labels_can_list_several_right_answers():
    questions = pd.DataFrame([{
        "question_id": 1, "question": "Which function checks the Bearer header?",
        "expected_source": "src/missing.py|src/auth.py", "expected_symbol": "validate_bearer_header",
    }])
    result = rp.evaluate_retrieval("hybrid", rp.build_index(rp.DEMO_REPO), questions).iloc[0]
    assert (result["source_hit"], result["symbol_hit"]) == (1, 1)
