"""What the Steps panel reports about an answer."""
import agent
import rag_pipeline as rp
from steps import Step, summary

QUESTION = "How is JWT expiry configured?"


def test_steps_of_the_normal_mode(fake_ollama, demo_index):
    _, docs, steps = rp.ask_with_steps(QUESTION, index=demo_index)
    assert [s.name for s in steps] == ["Search the code", "Write the answer", "Check the sources"]
    assert steps[0].detail == f"{len(docs)} results"
    assert (steps[1].tokens_read, steps[1].tokens_written) == (100, 20)
    assert steps[2].detail == "1 not in the evidence"
    assert all(s.seconds >= 0 for s in steps)


def test_steps_of_the_agent_show_what_it_looked_for(fake_ollama, demo_index):
    fake_ollama["next_answers"] = [
        {"best": [1], "enough": False, "look_up": ["DatabaseSettings"], "search_for": "token lifetime"},
        {"best": [1, 2], "enough": True, "look_up": [], "search_for": ""},
    ]
    _, _, steps = agent.ask_agent(QUESTION, index=demo_index)
    assert [s.name for s in steps][1:4] == ["Choose the evidence", "Look for what is missing", "Choose the evidence"]
    assert steps[2].detail == 'DatabaseSettings, "token lifetime"'
    assert steps[3].detail.startswith("kept 2 of ")
    assert sum(s.tokens_read + s.tokens_written for s in steps) == 3 * 120


def test_no_tokens_without_a_model(demo_index):
    _, _, steps = rp.ask_with_steps(QUESTION, index=demo_index)
    assert "tokens" not in summary(steps)


def test_summary():
    assert summary([Step("a", "", 1.24, 1000, 200), Step("b", "", 0.1)]) == "1.3 seconds, 1,200 tokens"
    assert summary([Step("a", "", 0.001)]) == "under 0.1 seconds"
