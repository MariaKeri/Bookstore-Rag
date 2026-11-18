import logging
from pathlib import Path

from pypdf import PdfReader

from ..models import Page

log = logging.getLogger(__name__)


def extract(path: Path) -> list[Page]:
    """Extract text per page. Pages without a text layer (scans) are skipped."""
    path = Path(path)
    try:
        reader = PdfReader(str(path))
        raw = [(i, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages, 1)]
    except Exception as exc:  # corrupt/encrypted PDF must not stop the whole ingest
        log.warning("%s: cannot read PDF (%s), skipped", path.name, exc)
        return []
    pages = []
    for i, text in raw:
        if not text:
            log.warning("%s: page %d has no text layer, skipped", path.name, i)
            continue
        pages.append(Page(path.name, i, text))
    if not pages:
        log.warning("%s: no extractable text at all (scanned PDF?), skipped", path.name)
    return pages
