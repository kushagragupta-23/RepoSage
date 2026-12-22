from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent import ask_agent
from rag_pipeline import IndexNotBuiltError, ask_with_steps, index_info, ingest

app = FastAPI(title="RepoSage API", version="1.1.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    method: str = "hybrid"
    agent: bool = False  # Search in several steps, with 2 or 3 language model calls instead of 1.


class IngestRequest(BaseModel):
    repo_path: str = Field(min_length=1)


def _http_error(exc: Exception) -> HTTPException:
    """Bad input is 400, a missing index is 409, and anything else means a model or server problem."""
    status = 409 if isinstance(exc, IndexNotBuiltError) else 400 if isinstance(exc, ValueError) else 503
    return HTTPException(status_code=status, detail=f"{type(exc).__name__}: {exc}")


@app.get("/health")
def health():
    return {"status": "ok", "index": index_info()}


@app.post("/ingest")
def build_index(request: IngestRequest):
    try:
        return ingest(request.repo_path)
    except Exception as exc:
        raise _http_error(exc) from exc


@app.post("/ask")
def ask_reposage(request: AskRequest):
    try:
        answer, docs, steps = (ask_agent if request.agent else ask_with_steps)(request.question, request.method)
    except Exception as exc:
        raise _http_error(exc) from exc
    return {
        "answer": answer.model_dump(),
        "retrieved": [
            {
                "path": d.metadata.get("relative_path"),
                "symbol": d.metadata.get("symbol"),
                "line_start": d.metadata.get("line_start"),
                "line_end": d.metadata.get("line_end"),
            }
            for d in docs
        ],
        "steps": [asdict(step) for step in steps],
    }
