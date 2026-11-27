import argparse
from pathlib import Path

from researchmind.ingestion.collect import collect
from researchmind.evaluation.retrieval_eval import evaluate
from researchmind.ingestion.process import process


def main() -> None:
    parser = argparse.ArgumentParser(prog="researchmind", description="PDF ingestion and BM25 baseline")
    commands = parser.add_subparsers(dest="command", required=True)

    collect_parser = commands.add_parser("collect", help="collect arXiv metadata and PDFs")
    collect_parser.add_argument("--limit", type=int, default=300)
    collect_parser.add_argument("--start-year", type=int, default=2020)
    collect_parser.add_argument("--end-year", type=int, default=2026)
    collect_parser.add_argument("--metadata-only", action="store_true")

    process_parser = commands.add_parser("process", help="extract, clean, and chunk downloaded PDFs")
    process_parser.add_argument("--chunk-size", type=int, default=900)
    process_parser.add_argument("--overlap", type=int, default=150)

    eval_parser = commands.add_parser("evaluate", help="evaluate BM25 on labeled queries")
    eval_parser.add_argument("--k", type=int, default=10)

    args = parser.parse_args()
    if args.command == "collect":
        count = collect(args.limit, start_year=args.start_year, end_year=args.end_year,
                        download=not args.metadata_only)
        print(f"Recorded {count} papers (new or updated metadata records).")
    elif args.command == "process":
        paper_count, chunk_count = process(chunk_size=args.chunk_size, overlap=args.overlap)
        print(f"Processed {paper_count} PDFs into {chunk_count} chunks.")
    else:
        result = evaluate(k=args.k)
        print(f"BM25 metrics over {result['query_count']} queries: {result['metrics']}")


if __name__ == "__main__":
    main()
