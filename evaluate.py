import argparse
import sys
from pathlib import Path

import pandas as pd

from rag_pipeline import DEMO_REPO, METHODS, TOP_K, build_index, evaluate_retrieval

OUTPUT_DIR = Path(__file__).resolve().parent / "evaluation"

parser = argparse.ArgumentParser(description="Compare RepoSage retrieval methods on the bundled demo repository.")
parser.add_argument("--methods", nargs="+", choices=METHODS, default=["similarity", "mmr", "bm25", "hybrid"])
parser.add_argument("--min-hit-rate", type=float, help="Fail if hybrid source_hit is lower than this. Used by CI.")
args = parser.parse_args()

# Always a fresh index of the demo repository, whatever the user indexed for their own questions.
index = build_index(DEMO_REPO)
model = index.info["embedding_model"]
print(f"Embedding model: {model}. Every method returns at most {TOP_K} chunks.")

results = pd.concat([evaluate_retrieval(method, index) for method in args.methods], ignore_index=True)
results["symbol_hit"] = results["symbol_hit"].astype("Int64")
results.insert(2, "embedding_model", model)

summary = results.groupby("method", sort=False)[["source_hit", "symbol_hit", "reciprocal_rank"]].mean().astype(float).round(3)
summary.insert(0, "embedding_model", model)
print(summary.to_string())

results.to_csv(OUTPUT_DIR / "retrieval_results.csv", index=False)
summary.to_csv(OUTPUT_DIR / "retrieval_summary.csv")
print("Saved evaluation/retrieval_results.csv and evaluation/retrieval_summary.csv")

if args.min_hit_rate is not None:
    score = summary.loc["hybrid", "source_hit"]
    if score < args.min_hit_rate:
        sys.exit(f"Hybrid source_hit {score} is below the required {args.min_hit_rate}")
