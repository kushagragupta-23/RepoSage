"""Each rule in ranking.py, one at a time."""
from langchain_core.documents import Document

from rag_pipeline import code_tokens
from ranking import merge_lists, rank


def chunks(*rows):
    """Each row is (path, symbol, line_start, line_end)."""
    return [Document(page_content=symbol, metadata={
        "chunk_id": i, "relative_path": path, "symbol": symbol, "symbol_type": "FunctionDef",
        "line_start": start, "line_end": end,
    }) for i, (path, symbol, start, end) in enumerate(rows)]


def symbols(question, lists, every, k=4):
    return [doc.metadata["symbol"] for doc in rank(question, lists, every, k, code_tokens)]


def test_a_chunk_in_both_lists_beats_one_that_leads_a_single_list():
    a, b, c = chunks(("x.py", "a", 1, 9), ("y.py", "b", 1, 9), ("z.py", "c", 1, 9))
    scores = merge_lists([[a, b], [c, b]])
    assert scores[1] > scores[0] == scores[2]


def test_question_word_in_the_file_name_moves_a_chunk_up():
    every = chunks(("core.py", "first", 1, 9), ("sessions.py", "second", 1, 9))
    assert symbols("how is a session saved", [every], every)[0] == "second"
    assert symbols("how is a cookie saved", [every], every)[0] == "first"


def test_the_definition_of_a_named_function_comes_first_even_if_no_search_found_it():
    every = chunks(("a.py", "first", 1, 9), ("b.py", "load_user", 1, 9))
    assert symbols("What does load_user do?", [every[:1]], every)[0] == "load_user"


def test_tests_move_down_unless_the_question_is_about_tests():
    every = chunks(("tests/check.py", "in_tests", 1, 9), ("app.py", "in_app", 1, 9))
    assert symbols("how is a value parsed", [every], every)[0] == "in_app"
    assert symbols("which test parses a value", [every], every)[0] == "in_tests"


def test_the_same_lines_are_never_shown_twice():
    every = chunks(("a.py", "whole", 1, 20), ("a.py", "part", 5, 15), ("b.py", "other", 1, 9))
    assert symbols("anything", [every], every) == ["whole", "other"]


def test_other_files_get_a_place_before_more_of_the_same_file():
    every = chunks(*[("a.py", f"a{i}", i * 10, i * 10 + 5) for i in range(5)], ("b.py", "b", 1, 9))
    assert "b" in symbols("anything", [every, every[2:]], every, k=2)


def test_a_chunk_that_both_searches_put_on_top_always_stays():
    every = chunks(("a.py", "hash_it", 1, 2), ("a.py", "verify_it", 5, 6), ("b.py", "b", 1, 9), ("c.py", "c", 1, 9))
    a, b, c, d = every
    assert "verify_it" in symbols("anything", [[a, b, c, d], [b, a, c, d]], every, k=3)
    assert "verify_it" not in symbols("anything", [[a, c, d, b], [a, c, d, b]], every, k=3)


def test_nothing_found_gives_nothing():
    assert rank("anything", [[], []], [], 4, code_tokens) == []
