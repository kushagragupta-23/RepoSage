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
    "open-source": {"questions": "open_source_questions.csv", "output": "open_source"},
}
# The exact versions the open-source questions were written for.
PROJECTS = {
    "requests": ("https://github.com/psf/requests", "ef439eb779c1eba7cbdeeeb302b11e1e061b4b7d"),
    "httpx": ("https://github.com/encode/httpx", "b5addb64f0161ff6bfe94c124ef76f6a1fba5254"),
    "starlette": ("https://github.com/encode/starlette", "1894d0d89badf43bc8bfe03ed221a8b2e100b2ab"),
    "click": ("https://github.com/pallets/click", "04ef3a6f473deb2499721a8d11f92a7d2c0912f2"),
}


def questions_and_indexes(dataset: str, local_copy: str | None):
    """Yield each set of questions with a fresh index of the repository it is about."""
    questions = pd.read_csv(EVALUATION_DIR / DATASETS[dataset]["questions"], keep_default_na=False)
    if dataset == "demo":
        yield questions, build_index(local_copy or DEMO_REPO)
        return
    projects = PROJECTS if dataset == "open-source" else {"flask": (FLASK_URL, f"refs/tags/{FLASK_VERSION}")}
    for name, (url, ref) in projects.items():
        print(f"Indexing {name}. This takes a minute or more.", flush=True)
        if local_copy:
            index = build_index(Path(local_copy) / name if dataset == "open-source" else local_copy)
        else:
            index = build_github_index(url, ref=ref)
        yield (questions[questions["project"] == name] if "project" in questions else questions), index


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RepoSage retrieval methods on labelled questions.")
    parser.add_argument("--dataset", choices=DATASETS, default="demo",
                        help=f"demo: 20 questions on the bundled example. flask: 50 questions on Flask {FLASK_VERSION}. "
                             "open-source: 82 questions on requests, httpx, starlette and click.")
    parser.add_argument("--repo", help="Use this local copy instead of the default repository. For open-source, "
                                       "a folder that holds the four projects.")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["similarity", "mmr", "bm25", "hybrid"])
    parser.add_argument("--min-hit-rate", type=float, help="Fail if hybrid source_hit is lower than this. Used by CI.")
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]

    # Always a fresh index of the repository the questions are about, whatever the user indexed before.
    parts = []
    for questions, index in questions_and_indexes(args.dataset, args.repo):
        model = index.info["embedding_model"]
        print(f"{index.info['chunk_count']} chunks, embedding model {model}. Every method returns at most {TOP_K} chunks.")
        parts += [evaluate_retrieval(method, index, questions) for method in args.methods]
    results = pd.concat(parts, ignore_index=True)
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
