from dataclasses import dataclass, field


@dataclass(frozen=True)
class Page:
    source: str
    page: int
    text: str


@dataclass
class Chunk:
    id: str
    source: str
    page: int
    text: str
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Entity:
    name: str  # local IRI name, e.g. "book_hobbit" or "Fantasy"
    kind: str  # "individual" or "class"
    label: str


@dataclass(frozen=True)
class Fact:
    id: str  # "F1", "F2", ...
    text: str
    sparql: str


@dataclass
class Hit:
    chunk: Chunk
    score: float
    vec_score: float


@dataclass(frozen=True)
class Filters:
    genre: str | None = None
    language: str | None = None
    author: str | None = None
