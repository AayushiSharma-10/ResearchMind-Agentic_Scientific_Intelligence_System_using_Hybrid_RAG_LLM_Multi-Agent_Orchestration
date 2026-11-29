from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from researchmind.io_utils import read_jsonl, write_jsonl
from researchmind.ingestion.chunker import chunk_text
from researchmind.ingestion.cleaner import clean_text
from researchmind.ingestion.pdf_loader import extract_pdf


def process(root: Path = Path("data"), chunk_size: int = 900, overlap: int = 150) -> tuple[int, int]:
    metadata = read_jsonl(root / "raw" / "metadata.jsonl")
    papers, chunks = [], []
    for item in metadata:
        pdf_path = Path(item["pdf_path"])
        if not pdf_path.exists():
            continue
        try:
            text = extract_pdf(pdf_path)
        except Exception as exc:
            item["processing_error"] = str(exc)
            continue
        if not text:
            item["processing_error"] = "No extractable text; PDF may require OCR"
            continue
        page_count = len(PdfReader(pdf_path).pages)
        paper = {**item, "text": text, "page_count": page_count}
        papers.append(paper)
        for index, content in enumerate(chunk_text(text, chunk_size, overlap)):
            chunk = {
                "chunk_id": f"{item['arxiv_id']}::chunk-{index:04d}",
                "arxiv_id": item["arxiv_id"],
                "title": item["title"],
                "authors": item["authors"],
                "published": item["published"],
                "categories": item["categories"],
                "chunk_index": index,
                "text": content,
            }
            for field in ("doi", "abs_url", "pdf_url"):
                if field in item:
                    chunk[field] = item[field]
            chunks.append(chunk)
    out = root / "processed"
    write_jsonl(out / "papers.jsonl", papers)
    write_jsonl(out / "chunks.jsonl", chunks)
    return len(papers), len(chunks)
