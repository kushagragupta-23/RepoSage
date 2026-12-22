"""Score the answers that the language model writes, not only the search.

Each question lists the facts a right answer must contain. Some questions can't be answered from
the repository, and there the model should say so. The rules are plain text checks, so the score
is the same every time for the same answers and nobody has to trust a second model as the judge.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

import rag_pipeline as rp
from agent import ask_agent

EVALUATION_DIR = Path(__file__).resolve().parent / "evaluation"


def contains_fact(text: str, wordings: list[str]) -> bool:
    """True if any accepted wording is in the text as a whole word. "5" must not match "50"."""
    text = re.sub(r"[`*]", "", text.lower())
    return any(re.search(rf"(?<!\w){re.escape(w.lower())}(?!\w)", text) for w in wordings)


def score_answer(case: dict, answer: rp.CheckedResponse, docs: list) -> dict:
    text = " ".join([answer.answer, *answer.observed_evidence, *answer.likely_causes, *answer.recommended_steps])
    named = len(answer.source_references) + len(answer.unverified_references)
    answerable = bool(case["facts"])
    paths = [d.metadata["relative_path"] for d in docs]
    return {
        "question_id": case["id"],
        "question": case["question"],
        "answerable": answerable,
        # Shows whether a wrong answer came from the search or from the model.
        "source_found": any(p in case["source"].split("|") for p in paths) if answerable else None,
        "facts_found": sum(contains_fact(text, f) for f in case["facts"]) / len(case["facts"]) if answerable else None,
        "right_about_gap": answer.information_gap != answerable,
        "sources_in_evidence": len(answer.source_references) / named if named else None,
        "answer": answer.answer,
    }


def summarise(results: pd.DataFrame) -> dict:
    def average(column: str, rows: pd.DataFrame) -> float | None:
        values = rows[column].dropna().astype(float)
        return round(values.mean(), 3) if len(values) else None

    answerable = results["answerable"].astype(bool)
    return {
        "questions": len(results),
        "source_found": average("source_found", results),
        "facts_found": average("facts_found", results),
        "answered_when_possible": average("right_about_gap", results[answerable]),
        "admitted_gap_when_needed": average("right_about_gap", results[~answerable]),
        "sources_in_evidence": average("sources_in_evidence", results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score written answers about the bundled example project.")
    parser.add_argument("--method", choices=rp.METHODS, default="hybrid")
    parser.add_argument("--agent", action="store_true", help="Score the agent, which searches in several steps.")
    parser.add_argument("--delay", type=float, help="Seconds between questions. Default for Groq's free limit: 7, or 60 with --agent.")
    args = parser.parse_args()

    provider = rp.chat_provider()
    if provider == "none":
        sys.exit("This needs a language model. Start Ollama or set GROQ_API_KEY.")
    model = rp.GROQ_CHAT_MODEL if provider == "groq" else rp.OLLAMA_CHAT_MODEL
    delay = args.delay if args.delay is not None else (0 if provider != "groq" else 60 if args.agent else 7)
    cases = json.loads((EVALUATION_DIR / "answer_questions.json").read_text(encoding="utf-8"))
    index = rp.build_index(rp.DEMO_REPO)
    print(f"Asking {model} {len(cases)} questions")

    rows, failures = [], []
    for number, case in enumerate(cases):
        if number:
            time.sleep(delay)
        try:
            answer, docs, _ = (ask_agent if args.agent else rp.ask_with_steps)(case["question"], args.method, index)
        except Exception as exc:
            failures.append(case["id"])
            print(f"{case['id']} failed: {type(exc).__name__}: {exc}")
            continue
        rows.append(score_answer(case, answer, docs))
        print(f"{case['id']} done")

    # A partial run would look like a real score, so it isn't saved.
    if failures:
        sys.exit(f"{len(failures)} of {len(cases)} questions got no answer ({', '.join(failures)}). No score was saved.")

    results = pd.DataFrame(rows)
    summary = {"model": model, "embedding_model": index.info["embedding_model"], "method": args.method, "agent": args.agent, **summarise(results)}
    for measure, value in summary.items():
        print(f"{measure}: {value}")
    name = "agent_answer" if args.agent else "answer"
    results.to_csv(EVALUATION_DIR / f"{name}_results.csv", index=False)
    (EVALUATION_DIR / f"{name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation/{name}_results.csv and {name}_summary.json")


if __name__ == "__main__":
    main()
