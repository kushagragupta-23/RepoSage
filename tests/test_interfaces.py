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
    assert "Evidence" in [item.value for item in app.subheader]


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
