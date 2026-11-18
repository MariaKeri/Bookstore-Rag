import re

from .models import Fact, Hit

FALLBACK = "V dokumentoch to nie je."

SYSTEM = (
    "You answer questions about a bookstore catalog and related documents. "
    "Use only the Facts and Sources provided in the user message. "
    "After each statement cite the item that supports it, like [F1] or [S1]. "
    "Copy book titles, author names and numbers exactly as written in the Facts; "
    "never translate or paraphrase a title. "
    "Answer in the language of the question; Slovak questions are answered in correct Slovak "
    "(spisovná slovenčina), never in Czech. "
    "Every sentence based on Sources must end with its citation, like [S1]; leave out any claim you cannot cite. "
    "Answer only what the Sources support and do not comment on what is missing. "
    f"If nothing in the context is relevant, reply exactly: {FALLBACK}"
)


_EN_WORDS = re.compile(r"\b(what|which|who|how|why|where|when|is|are|do|does|the|books?)\b", re.I)


def is_english(question: str) -> bool:
    return question.isascii() and bool(_EN_WORDS.search(question))


def language_instruction(question: str) -> str:
    """Small models drift into Czech, so the target language is stated explicitly."""
    if is_english(question):
        return "Answer in English."
    return "Odpoveď napíš po slovensky (nie po česky), stručne a len z kontextu vyššie."


def build(question: str, facts: list[Fact], hits: list[Hit], history: list[dict]) -> list[dict]:
    """Chat messages: system, history, then one user message with Facts, Sources, Question."""
    sections = []
    if facts:
        sections.append("Facts:\n" + "\n".join(f"[{f.id}] {f.text}" for f in facts))
    if hits:
        lines = [
            f"[S{i}] {h.chunk.source} p.{h.chunk.page}: {h.chunk.text}"
            for i, h in enumerate(hits, 1)
        ]
        sections.append("Sources:\n" + "\n".join(lines))
    if facts:
        sections.append(
            "Fakty z katalógu sú už používateľovi zobrazené doslovne nad tvojou odpoveďou, "
            "nepreopakuj ich ani neprekladaj názvy. Doplň len to, čo k otázke pridávajú Sources. "
            "Ak Sources k otázke nič nepridávajú, nenapíš nič ďalšie."
        )
    sections.append(language_instruction(question))
    sections.append(f"Question:\n{question}")
    return [
        {"role": "system", "content": SYSTEM},
        *history,
        {"role": "user", "content": "\n\n".join(sections)},
    ]
