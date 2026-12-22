"""Run a graph and note what each step did, how long it took and how many tokens it used."""
from __future__ import annotations

import time
from dataclasses import dataclass

from langchain_core.callbacks import UsageMetadataCallbackHandler

NAMES = {
    "retrieve": "Search the code",
    "search": "Search the code",
    "choose": "Choose the evidence",
    "look_again": "Look for what is missing",
    "generate": "Write the answer",
    "check_sources": "Check the sources",
}


@dataclass
class Step:
    name: str
    detail: str
    seconds: float
    tokens_read: int = 0
    tokens_written: int = 0


def _detail(node: str, before: dict, result: dict) -> str:
    if node in ("retrieve", "search"):
        return f"{len(result.get('candidates', result.get('context', [])))} results"
    if node == "choose":
        return f"kept {len(result['context'])} of {len(before['candidates'])}"
    if node == "look_again":
        choice = before["choice"]
        return ", ".join([*choice.look_up, *([f'"{choice.search_for}"'] if choice.search_for.strip() else [])])
    if node == "check_sources":
        missing = len(result["answer"].unverified_references)
        return f"{missing} not in the evidence" if missing else "all in the evidence"
    return ""


def run_with_steps(graph, question: str) -> tuple[dict, list[Step]]:
    """Return the final state of the graph and its steps, in the order they happened."""
    usage = UsageMetadataCallbackHandler()
    state: dict = {"question": question}
    steps: list[Step] = []
    read = written = 0
    started = time.perf_counter()
    for update in graph.stream(state, config={"callbacks": [usage]}, stream_mode="updates"):
        finished = time.perf_counter()
        # The counter holds the total for each model so far. The difference is what this step used.
        total_read = sum(u["input_tokens"] for u in usage.usage_metadata.values())
        total_written = sum(u["output_tokens"] for u in usage.usage_metadata.values())
        for node, result in update.items():
            steps.append(Step(NAMES.get(node, node), _detail(node, state, result), finished - started,
                              total_read - read, total_written - written))
            state.update(result)
        started, read, written = finished, total_read, total_written
    return state, steps


def summary(steps: list[Step]) -> str:
    tokens = sum(step.tokens_read + step.tokens_written for step in steps)
    seconds = sum(step.seconds for step in steps)
    text = f"{seconds:.1f} seconds" if seconds >= 0.05 else "under 0.1 seconds"
    return f"{text}, {tokens:,} tokens" if tokens else text
