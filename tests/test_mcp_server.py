"""The MCP server, called the way an AI coding tool calls it. Skipped when the optional package is missing."""
import asyncio

import pytest

pytest.importorskip("mcp", reason="needs requirements-mcp.txt and Python 3.11+")

from mcp import Client

import mcp_server
import rag_pipeline as rp


def call(tool, **arguments):
    async def run():
        async with Client(mcp_server.server) as client:
            return await client.call_tool(tool, arguments)
    return asyncio.run(run())


def test_search_returns_places_and_text():
    rp.ingest()
    results = call("search_code", question="Which function checks the Bearer authorization header?").structured_content["result"]
    assert len(results) == 4
    found = next(r for r in results if r["symbol"] == "validate_bearer_header")
    assert found["source"].startswith("src/auth.py:") and "def validate_bearer_header" in found["text"]


def test_number_of_results_is_limited():
    rp.ingest()
    assert len(call("search_code", question="password", max_results=1).structured_content["result"]) == 1
    assert len(call("search_code", question="password", max_results=9999).structured_content["result"]) == mcp_server.MAX_RESULTS


def test_symbols_of_a_file():
    rp.ingest()
    names = [s["name"] for s in call("list_symbols", path="src/security.py").structured_content["result"]]
    assert names == ["hash_password", "verify_password"]


def test_files_outside_the_repository_are_refused():
    rp.ingest()
    result = call("list_symbols", path="../../../ingest.py")
    assert result.is_error and "inside the repository" in str(result.content)


def test_a_missing_index_gives_a_helpful_error():
    result = call("search_code", question="password")
    assert result.is_error and "python ingest.py" in str(result.content)
