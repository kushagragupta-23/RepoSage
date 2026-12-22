import argparse
import sys

from agent import ask_agent
from rag_pipeline import METHODS, IndexNotBuiltError, ask_with_steps, chat_provider, index_info
from steps import summary


def print_list(title: str, items: list[str]) -> None:
    if items:
        print(f"\n{title}")
        for item in items:
            print("-", item)


parser = argparse.ArgumentParser(description="Ask RepoSage a codebase question.")
parser.add_argument("question", nargs="*", help="Question to ask")
parser.add_argument("--method", choices=METHODS, default="hybrid", help="How to search the repository")
parser.add_argument("--agent", action="store_true", help="Search in several steps. Takes 2 or 3 language model calls instead of 1")
args = parser.parse_args()

question = " ".join(args.question).strip() or input("Developer question: ").strip()
if not question:
    sys.exit("Please type a question.")
if args.agent and chat_provider() == "none":
    sys.exit("--agent needs a language model. Start Ollama or set GROQ_API_KEY.")
print("Indexed repository:", index_info().get("repo_path", "not indexed"))
try:
    answer, docs, steps = (ask_agent if args.agent else ask_with_steps)(question, args.method)
except IndexNotBuiltError as exc:
    sys.exit(str(exc))

print("\nANSWER\n", answer.answer)
print_list("OBSERVED EVIDENCE", answer.observed_evidence)
print_list("LIKELY CAUSES", answer.likely_causes)
print_list("RECOMMENDED STEPS", answer.recommended_steps)
print_list("SOURCES", answer.source_references)
print_list("SOURCES THE MODEL NAMED BUT DID NOT RECEIVE (do not trust)", answer.unverified_references)
print("\nINFORMATION GAP:", answer.information_gap)
print_list("STEPS", [f"{step.name}: {step.detail or 'done'} ({summary([step])})" for step in steps])
print("\nTOTAL:", summary(steps))
