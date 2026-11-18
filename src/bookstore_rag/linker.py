import re
import unicodedata
from pathlib import Path

import yaml

from .models import Entity
from .ontology import NS, Ontology

# Generic root classes would match ordinary words ("order", "book", "author").
ROOT_CLASSES = {"Book", "Order", "Customer", "Author", "Publisher", "Language", "BookFormat"}
_SKIP_INDIVIDUAL_PREFIXES = ("customer_", "order_")
_ARTICLES = ("the ", "a ", "an ")


def strip_diacritics(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize(s: str) -> str:
    return strip_diacritics(s).lower()


def _rx(term: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")


class Linker:
    """Matches ontology labels and synonyms in free text."""

    def __init__(self, onto: Ontology, synonyms_path: Path):
        syn = yaml.safe_load(Path(synonyms_path).read_text(encoding="utf-8")) or {}
        self._terms: list[tuple[Entity, re.Pattern, str]] = []
        # short book titles ("It") in strict mode count only next to their author
        self._requires: dict[str, set[str]] = {}
        for name in sorted(onto.individuals()):
            if name.startswith(_SKIP_INDIVIDUAL_PREFIXES):
                continue
            ent = Entity(name, "individual", onto.label(name))
            if len(strip_diacritics(ent.label).replace(" ", "")) <= 3:
                self._requires[name] = {
                    str(a).removeprefix(str(NS)) for a in onto.graph.objects(NS[name], NS.hasAuthor)
                }
            self._add(ent, ent.label, syn.get(name, []), "Author" in onto.classes_of(name))
        for name in sorted(onto.classes() - ROOT_CLASSES):
            ent = Entity(name, "class", onto.label(name))
            self._add(ent, ent.label, syn.get(name, []), False)

    def _add(self, ent: Entity, label: str, synonyms: list[str], is_author: bool) -> None:
        full = strip_diacritics(label)
        short = len(full.replace(" ", "")) <= 3
        self._terms.append((ent, _rx(full if short else full.lower()), "cs" if short else "ci"))
        low = full.lower()
        for art in _ARTICLES:
            if low.startswith(art) and len(low) - len(art) > 3:
                self._terms.append((ent, _rx(low[len(art):]), "ci"))
        for s in synonyms:
            self._terms.append((ent, _rx(normalize(s)), "ci"))
        if is_author and " " in full:
            surname = full.split()[-1]
            if len(surname) >= 4:
                self._terms.append((ent, _rx(surname.lower()), "sur_ci"))
                self._terms.append((ent, _rx(surname), "sur_cs"))

    def link(self, text: str, strict: bool = False) -> list[Entity]:
        norm, stripped = normalize(text), strip_diacritics(text)
        found: dict[str, Entity] = {}
        short_only: set[str] = set()
        for ent, rx, mode in self._terms:
            if ent.name in found and ent.name not in short_only:
                continue
            if mode == "sur_ci" and strict or mode == "sur_cs" and not strict:
                continue
            if mode in ("ci", "sur_ci"):
                hit = rx.search(norm) is not None
            elif mode == "sur_cs":
                hit = rx.search(stripped) is not None
            else:  # short label, case-sensitive, never at sentence start ("It was ...")
                hit = any(_mid_sentence(stripped, m.start()) for m in rx.finditer(stripped))
                if hit and ent.name not in found:
                    short_only.add(ent.name)
                    found[ent.name] = ent
                continue
            if hit:
                found[ent.name] = ent
                short_only.discard(ent.name)
        if strict:
            for name in short_only:
                if name in self._requires and not self._requires[name] & found.keys():
                    del found[name]
        return sorted(found.values(), key=lambda e: (e.kind, e.name))


def _mid_sentence(text: str, pos: int) -> bool:
    before = text[:pos].rstrip(" \t\"'\u201e\u201c(")
    return bool(before) and before[-1] not in ".!?\n"


_CACHE: dict[tuple[int, str], Linker] = {}


def link(text: str, onto: Ontology, synonyms_path: Path, strict: bool = False) -> list[Entity]:
    key = (id(onto), str(synonyms_path))
    if key not in _CACHE:
        _CACHE[key] = Linker(onto, synonyms_path)
    return _CACHE[key].link(text, strict=strict)
