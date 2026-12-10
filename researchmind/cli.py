import argparse

from researchmind.evaluation.retrieval_eval import evaluate
from researchmind.ingestion.collect import collect
from researchmind.ingestion.process import process
from researchmind.retrieval.index_builder import build_corpus_indexes


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="researchmind", description="Research-paper ingestion and retrieval"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    collect_parser = commands.add_parser("collect", help="collect arXiv metadata and PDFs")
    collect_parser.add_argument("--limit", type=int, default=300)
    collect_parser.add_argument("--start-year", type=int, default=2020)
    collect_parser.add_argument("--end-year", type=int, default=2026)
    collect_parser.add_argument("--metadata-only", action="store_true")

    process_parser = commands.add_parser(
        "process", help="extract, clean, and chunk downloaded PDFs"
    )
    process_parser.add_argument("--chunk-size", type=int, default=900)
    process_parser.add_argument("--overlap", type=int, default=150)

    commands.add_parser(
        "index", help="build persistent BM25 and FAISS indexes from processed chunks"
    )

    eval_parser = commands.add_parser("evaluate", help="evaluate BM25 on labeled queries")
    eval_parser.add_argument("--k", type=int, default=10)

    args = parser.parse_args()
    if args.command == "collect":
        count = collect(
            args.limit,
            start_year=args.start_year,
            end_year=args.end_year,
            download=not args.metadata_only,
        )
        print(f"Recorded {count} papers (new or updated metadata records).")
    elif args.command == "process":
        paper_count, chunk_count = process(chunk_size=args.chunk_size, overlap=args.overlap)
        print(f"Processed {paper_count} PDFs into {chunk_count} chunks.")
    elif args.command == "index":
        chunk_count, bm25_path, faiss_path = build_corpus_indexes()
        print(f"Indexed {chunk_count} corpus chunks.")
        print(f"BM25 index: {bm25_path}")
        print(f"FAISS index: {faiss_path}")
    elif args.command == "evaluate":
        result = evaluate(k=args.k)
        print(f"BM25 metrics over {result['query_count']} queries: {result['metrics']}")


if __name__ == "__main__":
    main()
