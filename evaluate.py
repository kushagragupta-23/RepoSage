import argparse
import sys
from pathlib import Path

import pandas as pd

from rag_pipeline import DEMO_REPO, METHODS, TOP_K, build_github_index, build_index, evaluate_retrieval

EVALUATION_DIR = Path(__file__).resolve().parent / "evaluation"
FLASK_URL, FLASK_VERSION = "https://github.com/pallets/flask", "3.1.0"
DATASETS = {
    "demo": {"questions": "evaluation_questions.csv", "output": "retrieval"},
    "flask": {"questions": "flask_questions.csv", "output": "flask"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RepoSage retrieval methods on labelled questions.")
    parser.add_argument("--dataset", choices=DATASETS, default="demo",
                        help=f"demo: 20 questions on the bundled example. flask: 50 questions on Flask {FLASK_VERSION}.")
    parser.add_argument("--repo", help="Use this local copy of the repository instead of the default one.")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["similarity", "mmr", "bm25", "hybrid"])
    parser.add_argument("--min-hit-rate", type=float, help="Fail if hybrid source_hit is lower than this. Used by CI.")
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]

    # Always a fresh index of the repository the questions are about, whatever the user indexed before.
    if args.dataset == "flask" and not args.repo:
        print(f"Downloading and indexing Flask {FLASK_VERSION}. This takes a few minutes.")
        index = build_github_index(FLASK_URL, ref=f"refs/tags/{FLASK_VERSION}")
    else:
        index = build_index(args.repo or DEMO_REPO)
    model = index.info["embedding_model"]
    print(f"{index.info['chunk_count']} chunks, embedding model {model}. Every method returns at most {TOP_K} chunks.")

    questions = EVALUATION_DIR / dataset["questions"]
    results = pd.concat([evaluate_retrieval(method, index, questions) for method in args.methods], ignore_index=True)
    results["symbol_hit"] = results["symbol_hit"].astype("Int64")
    results.insert(3, "embedding_model", model)

    metrics = ["source_hit", "symbol_hit", "reciprocal_rank"]
    summary = results.groupby("method", sort=False)[metrics].mean().astype(float).round(3)
    summary.insert(0, "embedding_model", model)
    print(summary.to_string())
    if results["kind"].any():
        print("\nsource_hit by kind of question")
        print(results.pivot_table(index="method", columns="kind", values="source_hit", sort=False).round(3).to_string())
    else:
        results = results.drop(columns="kind")

    results.to_csv(EVALUATION_DIR / f"{dataset['output']}_results.csv", index=False)
    summary.to_csv(EVALUATION_DIR / f"{dataset['output']}_summary.csv")
    print(f"\nSaved evaluation/{dataset['output']}_results.csv and {dataset['output']}_summary.csv")

    if args.min_hit_rate is not None and summary.loc["hybrid", "source_hit"] < args.min_hit_rate:
        sys.exit(f"Hybrid source_hit {summary.loc['hybrid', 'source_hit']} is below the required {args.min_hit_rate}")


if __name__ == "__main__":
    main()
