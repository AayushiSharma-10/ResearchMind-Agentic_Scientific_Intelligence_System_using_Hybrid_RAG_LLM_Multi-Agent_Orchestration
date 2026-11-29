"""Run Member 1's non-destructive BM25 evaluation: python -m member1_work."""

import argparse

from .member1_retrieval_evaluation import evaluate_bm25_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Member 1 retrieval evaluation")
    parser.add_argument("--data", default="data", help="Existing project data directory")
    parser.add_argument("-k", "--k", type=int, default=10,
                        help="Cutoff for Precision@K and Recall@K")
    args = parser.parse_args()
    result = evaluate_bm25_baseline(args.data, k=args.k)
    print(f"Queries: {result['query_count']}; metrics: {result['metrics']}")
    print(f"Report: {result['output_path']}")


if __name__ == "__main__":
    main()
