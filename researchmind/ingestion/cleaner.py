from __future__ import annotations

import re


def clean_text(text: str) -> str:
    """Normalize PDF artifacts while retaining scientific punctuation and symbols."""
    text = text.replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = text.replace("\r", "\n")
    text = re.sub(r"(?m)^\s*\d+\s*$", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()
