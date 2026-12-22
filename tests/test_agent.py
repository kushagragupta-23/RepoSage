"""The agent's own decisions, with a stand-in model that gives the choices each test needs."""
import json

import pytest

import agent
import rag_pipeline as rp

QUESTION = "Which function checks the Bearer authorization header?"


def choice(best=(1,), enough=True, look_up=(), search_for=""):
    return {"best": list(best), "enough": enough, "look_up": list(look_up), "search_for": search_for}


def symbols(docs):
    return [doc.metadata.get("symbol") for doc in docs]


def test_it_answers_with_only_the_results_it_chose(fake_ollama, demo_index):
    listed = rp.select_retriever("hybrid", demo_index, k=agent.MAX_CANDIDATES).invoke(QUESTION)
    fake_ollama["next_answers"] = [choice(best=[3, 1])]
    answer, docs, _ = agent.ask_agent(QUESTION, index=demo_index)
    assert [d.metadata["chunk_id"] for d in docs] == [listed[2].metadata["chunk_id"], listed[0].metadata["chunk_id"]]
    assert len(fake_ollama["prompts"]) == 2
    assert answer.unverified_references  # The source check still runs at the end.


def test_it_looks_up_a_function_by_name_and_chooses_again(fake_ollama, demo_index):
    fake_ollama["next_answers"] = [choice(enough=False, look_up=["DatabaseSettings"]), choice(best=[2, 1])]
    _, docs, _ = agent.ask_agent(QUESTION, index=demo_index)
    assert symbols(docs)[0] == "DatabaseSettings"
    assert len(fake_ollama["prompts"]) == 3


def test_it_searches_again_in_other_words(fake_ollama, demo_index):
    fake_ollama["next_answers"] = [choice(enough=False, search_for="database pool size"), choice(best=[2])]
    agent.ask_agent(QUESTION, index=demo_index)
    second_list = json.dumps(fake_ollama["prompts"][1])
    assert "pool_size" in second_list


def test_it_never_makes_more_than_three_calls(fake_ollama, demo_index):
    fake_ollama["next_answers"] = [choice(enough=False, search_for="more")] * 2
    agent.ask_agent(QUESTION, index=demo_index)
    assert len(fake_ollama["prompts"]) == 3


def test_it_does_not_search_again_without_something_to_look_for(fake_ollama, demo_index):
    fake_ollama["next_answers"] = [choice(enough=False)]
    agent.ask_agent(QUESTION, index=demo_index)
    assert len(fake_ollama["prompts"]) == 2


def test_a_choice_in_the_wrong_format_falls_back_to_the_search_order(fake_ollama, demo_index):
    fake_ollama["next_answers"] = [{"something": "else"}]
    _, docs, _ = agent.ask_agent(QUESTION, index=demo_index)
    assert docs == rp.retrieve_only(QUESTION, index=demo_index)


@pytest.mark.parametrize("best", [[], [99, 0, -1]])
def test_a_useless_choice_falls_back_to_the_search_order(fake_ollama, demo_index, best):
    fake_ollama["next_answers"] = [choice(best=best)]
    _, docs, _ = agent.ask_agent(QUESTION, index=demo_index)
    assert docs == rp.retrieve_only(QUESTION, index=demo_index)
