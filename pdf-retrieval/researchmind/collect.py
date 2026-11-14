from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from researchmind.io_utils import read_jsonl, write_jsonl


def collect(limit: int = 300, root: Path = Path("data/raw"), start_year: int = 2020,
            end_year: int = 2026, download: bool = True) -> int:
    """Collect a bounded arXiv corpus using the official arXiv API client."""
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    if start_year > end_year:
        raise ValueError("start_year must be no later than end_year")

    root.mkdir(parents=True, exist_ok=True)
    pdf_dir = root / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = root / "metadata.jsonl"
    existing = {row["arxiv_id"]: row for row in read_jsonl(metadata_path)}
    query = f"(cat:cs.CL OR cat:cs.IR OR cat:cs.AI) AND submittedDate:[{start_year}01010000 TO {end_year}12312359]"
    added = 0
    offset = 0
    ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    while len(existing) < limit:
        params = urlencode({"search_query": query, "start": offset, "max_results": min(100, limit - len(existing)),
                            "sortBy": "submittedDate", "sortOrder": "descending"})
        request = Request(f"https://export.arxiv.org/api/query?{params}", headers={"User-Agent": "ResearchMind/0.1 (academic pilot)"})
        with urlopen(request, timeout=60) as response:
            feed = ET.fromstring(response.read())
        entries = feed.findall("a:entry", ns)
        if not entries:
            break
        for entry in entries:
            abs_url = entry.findtext("a:id", namespaces=ns)
            paper_id = abs_url.rsplit("/", 1)[-1]
            pdf_path = pdf_dir / f"{paper_id.replace('/', '_')}.pdf"
            pdf_url = abs_url.replace("/abs/", "/pdf/") + ".pdf"
            row = {
                "arxiv_id": paper_id,
                "title": " ".join((entry.findtext("a:title", namespaces=ns) or "").split()),
                "authors": [node.findtext("a:name", namespaces=ns) for node in entry.findall("a:author", ns)],
                "abstract": " ".join((entry.findtext("a:summary", namespaces=ns) or "").split()),
                "categories": [node.attrib.get("term", "") for node in entry.findall("a:category", ns)],
                "published": entry.findtext("a:published", namespaces=ns),
                "updated": entry.findtext("a:updated", namespaces=ns),
                "doi": entry.findtext("arxiv:doi", namespaces=ns),
                "abs_url": abs_url,
                "pdf_url": pdf_url,
                "pdf_path": str(pdf_path),
            }
            if download and not pdf_path.exists():
                try:
                    with urlopen(Request(pdf_url, headers={"User-Agent": "ResearchMind/0.1 (academic pilot)"}), timeout=120) as response:
                        pdf_path.write_bytes(response.read())
                    time.sleep(3.0)
                except Exception as exc:
                    row["download_error"] = str(exc)
            existing[paper_id] = row
            added += 1
            write_jsonl(metadata_path, existing.values())
            if len(existing) >= limit:
                break
        offset += len(entries)
        time.sleep(3.0)
    return added
