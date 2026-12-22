import argparse
import sys

from rag_pipeline import METHODS, IndexNotBuiltError, ask, index_info


def print_list(title: str, items: list[str]) -> None:
    if items:
        print(f"\n{title}")
        for item in items:
            print("-", item)


parser = argparse.ArgumentParser(description="Ask RepoSage a codebase question.")
parser.add_argument("question", nargs="*", help="Question to ask")
parser.add_argument("--method", choices=METHODS, default="hybrid", help="How to search the repository")
args = parser.parse_args()

question = " ".join(args.question).strip() or input("Developer question: ").strip()
if not question:
    sys.exit("Please type a question.")
print("Indexed repository:", index_info().get("repo_path", "not indexed"))
try:
    answer, docs = ask(question, args.method)
except IndexNotBuiltError as exc:
    sys.exit(str(exc))

print("\nANSWER\n", answer.answer)
print_list("OBSERVED EVIDENCE", answer.observed_evidence)
print_list("LIKELY CAUSES", answer.likely_causes)
print_list("RECOMMENDED STEPS", answer.recommended_steps)
print_list("SOURCES", answer.source_references)
print_list("SOURCES THE MODEL NAMED BUT DID NOT RECEIVE (do not trust)", answer.unverified_references)
print("\nINFORMATION GAP:", answer.information_gap)
