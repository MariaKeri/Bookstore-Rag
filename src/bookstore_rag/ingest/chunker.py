import re

from ..models import Chunk, Page

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _sentences(text: str, size: int) -> list[str]:
    out: list[str] = []
    for s in _SENTENCE_END.split(" ".join(text.split())):
        if not s:
            continue
        out.extend(s[i : i + size] for i in range(0, len(s), size))  # hard-split long ones
    return out


def _page_chunks(page: Page, size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    for s in _sentences(page.text, size):
        if cur and len(" ".join(cur + [s])) > size:
            chunks.append(" ".join(cur))
            tail: list[str] = []
            for prev in reversed(cur):  # overlap = trailing whole sentences
                if len(" ".join([prev] + tail)) > overlap:
                    break
                tail.insert(0, prev)
            cur = tail if len(" ".join(tail + [s])) <= size else []
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk(pages: list[Page], size: int = 800, overlap: int = 120) -> list[Chunk]:
    out: list[Chunk] = []
    for page in pages:
        for n, text in enumerate(_page_chunks(page, size, overlap)):
            out.append(Chunk(f"{page.source}:{page.page}:{n}", page.source, page.page, text))
    return out
