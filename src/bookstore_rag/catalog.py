"""Book catalogue built from the ontology, for the Katalóg tab and sidebar filters."""
from .models import Filters
from .ontology import NS, Ontology, local

HIDDEN_COLUMNS = ("id", "classes", "authors", "lang_classes")


def _value(onto: Ontology, subject: str, prop: str) -> str:
    v = onto.graph.value(NS[subject], NS[prop])
    return "" if v is None else str(v)


def _objects(onto: Ontology, subject: str, prop: str) -> list[str]:
    return sorted(local(o) for o in onto.graph.objects(NS[subject], NS[prop]))


def _class_labels(onto: Ontology, individuals: list[str]) -> str:
    return ", ".join(onto.label(c) for i in individuals for c in onto.direct_classes(i))


def catalog_rows(onto: Ontology) -> list[dict]:
    rows = []
    for b in sorted(onto.individuals_of("Book")):
        authors = _objects(onto, b, "hasAuthor")
        langs = _objects(onto, b, "hasLanguage")
        publishers = _objects(onto, b, "publishedBy")
        lang_classes = set().union(*(onto.classes_of(x) for x in langs)) - {"Language"}
        rows.append({
            "id": b,
            "Názov": _value(onto, b, "hasTitle"),
            "Autor": ", ".join(onto.label(a) for a in authors),
            "Žáner": ", ".join(onto.label(c) for c in onto.direct_classes(b)),
            "Jazyk": _class_labels(onto, langs),
            "Formát": _class_labels(onto, _objects(onto, b, "hasFormat")),
            "Vydavateľ": ", ".join(onto.label(p) for p in publishers),
            "Rok": _value(onto, b, "hasPublicationYear"),
            "Cena": _value(onto, b, "hasPrice"),
            "Sklad": _value(onto, b, "hasStock"),
            "classes": onto.classes_of(b),
            "authors": set(authors),
            "lang_classes": lang_classes,
        })
    return rows


def filter_rows(rows: list[dict], f: Filters) -> list[dict]:
    return [
        r for r in rows
        if (not f.genre or f.genre in r["classes"])
        and (not f.language or f.language in r["lang_classes"])
        and (not f.author or f.author in r["authors"])
    ]


def _class_options(onto: Ontology, root: str) -> list[tuple[str, str]]:
    names = [
        c for c in onto.classes()
        if c != root and root in onto.ancestors(c) and onto.individuals_of(c)
    ]
    return sorted(((c, onto.label(c)) for c in names), key=lambda x: x[1])


def genre_options(onto: Ontology) -> list[tuple[str, str]]:
    return _class_options(onto, "Book")


def language_options(onto: Ontology) -> list[tuple[str, str]]:
    return _class_options(onto, "Language")


def author_options(onto: Ontology) -> list[tuple[str, str]]:
    return sorted(((a, onto.label(a)) for a in onto.individuals_of("Author")), key=lambda x: x[1])
