"""Stand-ins that let the whole pipeline run in tests without Ollama, a GPU or the internet."""
import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rag_pipeline as rp  # noqa: E402


def word_vector(text: str, size: int = 512) -> list[float]:
    """Texts that share words get similar vectors. Crude, but the same every time."""
    vector = [0.0] * size
    for token in rp.code_tokens(text):
        vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % size] += 1.0
    # Real models hardly ever score two texts exactly the same. Without this, ties come back in any order.
    vector.append(0.1 + 0.1 * int(hashlib.md5(text.encode()).hexdigest()[:8], 16) / 16**8)
    length = sum(x * x for x in vector) ** 0.5
    return [x / length for x in vector]


class WordEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [word_vector(t) for t in texts]

    def embed_query(self, text):
        return word_vector(text)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Every test gets its own index folder and never talks to a real model."""
    monkeypatch.setattr(rp, "MODEL_PROVIDER", "none")
    monkeypatch.setattr(rp, "EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(rp, "LocalEmbeddings", WordEmbeddings)
    monkeypatch.setattr(rp, "CHROMA_DIR", tmp_path / "chroma_db")
    monkeypatch.setattr(rp, "INDEX_INFO", tmp_path / "index.json")
    monkeypatch.setattr(rp, "_saved_index", None)


@pytest.fixture
def demo_index():
    return rp.build_index(rp.DEMO_REPO)


@pytest.fixture
def fake_ollama(monkeypatch):
    """A tiny web server that speaks Ollama's API, so the real LangChain Ollama classes are tested."""
    seen = {"prompts": [], "next_answers": [], "answer": {
        "answer": "Tokens expire after 30 minutes by default.",
        "observed_evidence": ["ACCESS_TOKEN_EXPIRE_MINUTES defaults to 30"],
        "likely_causes": [],
        "recommended_steps": ["Set ACCESS_TOKEN_EXPIRE_MINUTES in the environment"],
        "source_references": ["docs/troubleshooting.md", "src/imaginary.py lines 1-5"],
        "information_gap": False,
    }}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body):
            data = json.dumps(body).encode() + b"\n"
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send({"models": []})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/embed":
                texts = request["input"]
                self._send({"model": request["model"], "embeddings": [word_vector(t) for t in ([texts] if isinstance(texts, str) else texts)]})
            else:
                seen["prompts"].append(request["messages"])
                answer = seen["next_answers"].pop(0) if seen["next_answers"] else seen["answer"]
                self._send({"model": request["model"], "created_at": "2026-01-01T00:00:00Z", "done": True, "done_reason": "stop",
                            "prompt_eval_count": 100, "eval_count": 20,
                            "message": {"role": "assistant", "content": json.dumps(answer)}})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(rp, "MODEL_PROVIDER", "auto")
    monkeypatch.setattr(rp, "EMBEDDING_PROVIDER", "auto")
    yield seen
    server.shutdown()
    server.server_close()
