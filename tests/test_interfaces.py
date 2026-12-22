from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import api
import rag_pipeline as rp

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_api_builds_an_index_and_answers():
    client = TestClient(api.app)
    assert client.post("/ask", json={"question": "Where is the token expiry?"}).status_code == 409
    assert client.post("/ingest", json={"repo_path": str(rp.DEMO_REPO)}).status_code == 200
    assert client.get("/health").json()["index"]["chunk_count"] > 0

    body = client.post("/ask", json={"question": "Which function checks the Bearer header?"}).json()
    assert "src/auth.py" in [item["path"] for item in body["retrieved"]]


@pytest.mark.parametrize("payload, status", [
    ({"question": ""}, 422),
    ({"question": "Where is the token expiry?", "method": "magic"}, 400),
])
def test_api_rejects_bad_requests(payload, status):
    rp.ingest()
    assert TestClient(api.app).post("/ask", json=payload).status_code == status


def test_app_answers_a_question():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    next(b for b in app.button if b.label == "Ask RepoSage").click().run()
    assert not app.exception
    assert len(app.code) > 0  # The evidence is shown as code.
    shown = " ".join(item.value for item in app.markdown)
    assert "src/auth.py" in shown
    assert "Search the code" in shown and "seconds" in shown


def test_app_can_search_in_several_steps(fake_ollama):
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.sidebar.toggle[0].set_value(True)
    next(b for b in app.button if b.label == "Ask RepoSage").click().run()
    assert not app.exception
    assert len(fake_ollama["prompts"]) == 2  # One to choose the evidence and one to answer.
    assert "240 tokens" in " ".join(item.value for item in app.markdown)


def test_app_hides_the_steps_switch_without_a_model():
    assert not AppTest.from_file(APP, default_timeout=30).run().sidebar.toggle


def test_api_can_use_the_agent(fake_ollama):
    rp.ingest()
    payload = {"question": "How is JWT expiry configured?", "agent": True}
    response = TestClient(api.app).post("/ask", json=payload)
    assert [step["tokens_read"] for step in response.json()["steps"]] == [0, 100, 100, 0]
    assert len(fake_ollama["prompts"]) == 2


def test_public_demo_hides_local_folders(monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert app.sidebar.radio[0].options == ["Example project", "GitHub repository"]


def test_app_explains_a_bad_github_link():
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.sidebar.radio[0].set_value("GitHub repository").run()
    app.sidebar.text_input[0].input("https://example.com/not/github")
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert "github.com/owner/name" in app.error[0].value


def test_app_escapes_file_names_from_a_repository(tmp_path):
    (tmp_path / "<img src=x onerror=alert(1)>.py").write_text("def pay():\n    return 1\n", encoding="utf-8")
    rp.ingest(tmp_path)
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.sidebar.radio[0].set_value("Folder on this computer").run()
    app.text_area[0].input("Which function is pay?").run()
    next(b for b in app.button if b.label == "Ask RepoSage").click().run()
    assert not app.exception
    page = " ".join(item.value for item in app.markdown if item.allow_html)
    assert "&lt;img" in page and "<img src=x" not in page
