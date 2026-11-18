"""Fixed SPARQL templates that turn linked ontology entities into prompt facts."""
import re

from .linker import normalize
from .models import Entity, Fact
from .ontology import NS, Ontology, local

PREFIXES = (
    f"PREFIX bookstore: <{NS}>\n"
    "PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n"
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
    "PREFIX owl: <http://www.w3.org/2002/07/owl#>\n"
)

_BOOKS_BY_CLASS = (
    "SELECT DISTINCT ?t WHERE {{ ?b a owl:NamedIndividual ; "
    "rdf:type/rdfs:subClassOf* bookstore:{cls} ; bookstore:hasTitle ?t }} ORDER BY ?t"
)
_BOOKS_BY_VALUE_CLASS = (  # language / format given as a class
    "SELECT DISTINCT ?t WHERE {{ ?b bookstore:{prop} ?v ; bookstore:hasTitle ?t . "
    "?v rdf:type/rdfs:subClassOf* bookstore:{cls} }} ORDER BY ?t"
)
_BOOKS_BY_VALUE = (  # author / publisher given as an individual
    "SELECT DISTINCT ?t WHERE {{ ?b bookstore:{prop} bookstore:{ind} ; "
    "bookstore:hasTitle ?t }} ORDER BY ?t"
)
_DETAILS = (
    "SELECT ?t ?price ?stock ?year ?pub ?lang ?auth WHERE {{ bookstore:{b} bookstore:hasTitle ?t . "
    "OPTIONAL {{ bookstore:{b} bookstore:hasPrice ?price }} "
    "OPTIONAL {{ bookstore:{b} bookstore:hasStock ?stock }} "
    "OPTIONAL {{ bookstore:{b} bookstore:hasPublicationYear ?year }} "
    "OPTIONAL {{ bookstore:{b} bookstore:publishedBy ?pub }} "
    "OPTIONAL {{ bookstore:{b} bookstore:hasLanguage ?lang }} "
    "OPTIONAL {{ bookstore:{b} bookstore:hasAuthor ?auth }} }}"
)
_CUSTOMER_ORDERS = (
    "SELECT ?o ?total ?date WHERE {{ ?o bookstore:placedBy bookstore:{c} ; "
    "bookstore:hasOrderTotal ?total ; bookstore:hasOrderDate ?date }} ORDER BY ?date"
)
_LARGE_ORDERS = (
    "SELECT ?o ?total (COUNT(?b) AS ?n) WHERE { ?o rdf:type/rdfs:subClassOf* bookstore:Order ; "
    "bookstore:hasOrderTotal ?total ; bookstore:containsBook ?b . FILTER(?total > 20) } "
    "GROUP BY ?o ?total HAVING (COUNT(?b) >= 3) ORDER BY ?o"
)


def _run(onto: Ontology, query: str) -> list:
    return list(onto.graph.query(PREFIXES + query))


def _titles(onto: Ontology, query: str) -> tuple[str, list[str]]:
    return PREFIXES + query, [str(r[0]) for r in _run(onto, query)]


def _books_fact(onto, header: str, query: str) -> tuple[str, str] | None:
    sparql, titles = _titles(onto, query)
    if not titles:
        return None
    return f"{header}: {'; '.join(titles)}.", sparql


def _order_books(onto: Ontology, order: str) -> str:
    books = onto.graph.objects(NS[order], NS.containsBook)
    return ", ".join(sorted(str(onto.graph.value(b, NS.hasTitle)) for b in books))


def facts(entities: list[Entity], question: str, onto: Ontology) -> list[Fact]:
    raw: list[tuple[str, str]] = []  # (text, sparql)
    targets: list[tuple[str, str]] = []

    for e in entities:
        if e.kind == "class":
            anc = onto.ancestors(e.name)
            if "Language" in anc:
                targets.append(("hasLanguage", e.name))
            elif "BookFormat" in anc:
                targets.append(("hasFormat", e.name))
            elif "Book" in anc:
                targets.append(("genre", e.name))
        else:
            kinds = onto.classes_of(e.name)
            if kinds & {"Language", "BookFormat"}:
                prop = "hasLanguage" if "Language" in kinds else "hasFormat"
                targets += [(prop, c) for c in onto.direct_classes(e.name)]
            elif "Author" in kinds:
                targets.append(("author", e.name))
            elif "Publisher" in kinds:
                targets.append(("publisher", e.name))
            elif "Book" in kinds:
                targets.append(("book", e.name))

    for isbn in re.findall(r"(?<!\d)97[89]\d{10}(?!\d)", question):
        for book in onto.graph.subjects(NS.hasISBN, None):
            if str(onto.graph.value(book, NS.hasISBN)) == isbn:
                targets.append(("book", local(book)))

    for kind, name in dict.fromkeys(targets):
        label = onto.label(name)
        if kind == "genre":
            r = _books_fact(onto, f"Knihy v kategórii {label}", _BOOKS_BY_CLASS.format(cls=name))
        elif kind in ("hasLanguage", "hasFormat"):
            r = _books_fact(
                onto, f"Knihy {'v jazyku' if kind == 'hasLanguage' else 'vo formáte'} {label}",
                _BOOKS_BY_VALUE_CLASS.format(prop=kind, cls=name),
            )
        elif kind in ("author", "publisher"):
            prop = "hasAuthor" if kind == "author" else "publishedBy"
            r = _books_fact(
                onto, f"Knihy {'autora' if kind == 'author' else 'vydavateľa'} {label}", _BOOKS_BY_VALUE.format(prop=prop, ind=name)
            )
        else:
            q = _DETAILS.format(b=name)
            rows = _run(onto, q)
            if not rows:
                continue
            t, price, stock, year, pub, lang, auth = (None if v is None else str(v) for v in rows[0])
            parts = [f"cena {price} €", f"na sklade {stock} ks", f"rok vydania {year}"]
            if auth:
                parts.append(f"autor {onto.label(local(auth))}")
            if pub:
                parts.append(f"vydavateľ {onto.label(local(pub))}")
            if lang:
                parts.append(f"jazyk {onto.label(local(lang))}")
            r = (f"{t}: " + ", ".join(parts) + ".", PREFIXES + q)
        if r:
            raw.append(r)

    nq = normalize(question)
    if "objednavk" in nq or re.search(r"\border", nq):
        if re.search(r"velk|large|big", nq):
            rows = _run(onto, _LARGE_ORDERS)
            if rows:
                items = [f"{local(r[0])} (suma {r[1]} €, {r[2]} knihy)" for r in rows]
                raw.append(
                    ("Veľké objednávky (suma nad 20 € a aspoň 3 knihy): " + "; ".join(items) + ".",
                     PREFIXES + _LARGE_ORDERS)
                )
        for c in sorted(n for n in onto.individuals() if n.startswith("customer_")):
            if re.search(rf"(?<!\w){re.escape(c.removeprefix('customer_'))}(?!\w)", nq):
                q = _CUSTOMER_ORDERS.format(c=c)
                rows = _run(onto, q)
                if rows:
                    items = [
                        f"{local(r[0])} ({str(r[2])[:10]}, suma {r[1]} €, knihy: {_order_books(onto, local(r[0]))})"
                        for r in rows
                    ]
                    raw.append((f"Objednávky zákazníka {c}: " + "; ".join(items) + ".", PREFIXES + q))

    return [Fact(f"F{i}", text, sparql) for i, (text, sparql) in enumerate(raw, 1)]
