from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

from researchmind.io_utils import read_jsonl, write_jsonl


def clean_text(text: str) -> str:
    """Normalize PDF artifacts while retaining scientific punctuation and symbols."""
    text = text.replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = text.replace("\r", "\n")
    text = re.sub(r"(?m)^\s*\d+\s*$", " ", text)  # isolated page numbers
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def extract_pdf(path: Path) -> str:
    document = PdfReader(path)
    return clean_text("\n\n".join(page.extract_text() or "" for page in document.pages))


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("require chunk_size > overlap >= 0")
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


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
