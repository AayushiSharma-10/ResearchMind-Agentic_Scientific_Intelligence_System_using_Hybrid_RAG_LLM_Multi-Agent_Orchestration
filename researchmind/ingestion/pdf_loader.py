from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from researchmind.ingestion.cleaner import clean_text


def extract_pdf(path: Path) -> str:
    document = PdfReader(path)
    return clean_text("\n\n".join(page.extract_text() or "" for page in document.pages))
