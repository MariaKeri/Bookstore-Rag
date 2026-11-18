import re
from pathlib import Path

from rdflib import OWL, RDF, RDFS, Graph, Namespace, URIRef

NS = Namespace("http://www.semanticweb.org/karinmajirska/ontologies/2026/bookstore#")
_NS_STR = str(NS)


def local(uri) -> str:
    return str(uri).removeprefix(_NS_STR)


def _split_camel(name: str) -> str:
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).replace("_", " ")
    return text.title() if text.islower() else text


class Ontology:
    def __init__(self, graph: Graph):
        self.graph = graph

    @classmethod
    def load(cls, path: Path) -> "Ontology":
        g = Graph()
        g.parse(str(path), format="xml")
        g.bind("bookstore", NS)
        return cls(g)

    def individuals(self) -> set[str]:
        return {local(s) for s in self.graph.subjects(RDF.type, OWL.NamedIndividual)}

    def classes(self) -> set[str]:
        return {
            local(s)
            for s in self.graph.subjects(RDF.type, OWL.Class)
            if str(s).startswith(_NS_STR)
        }

    def individuals_of(self, cls: str) -> set[str]:
        q = (
            "SELECT DISTINCT ?i WHERE { ?i a owl:NamedIndividual . "
            "?i rdf:type/rdfs:subClassOf* ?c }"
        )
        rows = self.graph.query(
            q,
            initBindings={"c": NS[cls]},
            initNs={"owl": OWL, "rdf": RDF, "rdfs": RDFS},
        )
        return {local(r[0]) for r in rows}

    def ancestors(self, cls: str) -> set[str]:
        """The class itself plus all its superclasses (local names)."""
        return {
            local(a)
            for a in self.graph.transitive_objects(NS[cls], RDFS.subClassOf)
            if isinstance(a, URIRef) and str(a).startswith(_NS_STR)
        }

    def direct_classes(self, individual: str) -> list[str]:
        """Asserted rdf:type classes of an individual (without owl:NamedIndividual)."""
        return sorted(
            local(t)
            for t in self.graph.objects(NS[individual], RDF.type)
            if t != OWL.NamedIndividual and str(t).startswith(_NS_STR)
        )

    def classes_of(self, individual: str) -> set[str]:
        out: set[str] = set()
        for t in self.graph.objects(NS[individual], RDF.type):
            for anc in self.graph.transitive_objects(t, RDFS.subClassOf):
                if isinstance(anc, URIRef) and str(anc).startswith(_NS_STR):
                    out.add(local(anc))
        return out

    def label(self, name: str) -> str:
        for prop in ("hasTitle", "hasName"):
            val = self.graph.value(NS[name], NS[prop])
            if val is not None:
                return str(val)
        return _split_camel(name)
