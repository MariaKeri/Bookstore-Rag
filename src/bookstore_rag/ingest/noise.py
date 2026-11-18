"""Heuristics that drop chunks which hurt retrieval: reference lists and non-Latin script."""
import re

_REF = re.compile(
    r"Retrieved|https?://|\bdoi\b|ISBN|Archived|\bpp?\.\s*\d|\bVol\.|\bEd\.|\(\d{4}[a-z]?\)"
    r"|\b\d{4}[a-zа-я]?:\s|\b\d{4},\s*s\.\s*\d|Praha:",
    re.IGNORECASE,
)
MAX_REFS_PER_CHUNK = 4
MAX_CYRILLIC_SHARE = 0.3


def is_noise(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if letters and sum("Ѐ" <= c <= "ӿ" for c in letters) / len(letters) > MAX_CYRILLIC_SHARE:
        return True
    return len(_REF.findall(text)) >= MAX_REFS_PER_CHUNK
