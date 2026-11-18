from bookstore_rag.facts import facts
from bookstore_rag.models import Entity


def cls(name):
    return Entity(name, "class", name)


def ind(name):
    return Entity(name, "individual", name)


def text_of(fs):
    return " ".join(f.text for f in fs)


def test_class_expands_to_four_fantasy_titles(onto):
    t = text_of(facts([cls("Fantasy")], "Aké fantasy knihy máme?", onto))
    for title in ("Harry Potter and the Philosopher's Stone", "The Hobbit",
                  "The Lord of the Rings", "Slovenské rozprávky"):
        assert title in t
    assert "The Shining" not in t


def test_fiction_returns_all_sixteen_books(onto):
    t = text_of(facts([cls("Fiction")], "všetka beletria", onto))
    titles = [onto.label(b) for b in onto.individuals_of("Book")]
    assert len(titles) == 16 and all(x in t for x in titles)


def test_author_books(onto):
    t = text_of(facts([ind("jrr_tolkien")], "Čo napísal Tolkien?", onto))
    assert "The Hobbit" in t and "The Lord of the Rings" in t
    assert "The Shining" not in t


def test_language_class_and_language_individual(onto):
    for ent in (cls("SlovakLanguage"), ind("slovak")):
        fs = facts([ent], "slovenské knihy", onto)
        t = text_of(fs)
        assert "Nech svieti slnko" in t and "Slovenské rozprávky" in t
        assert "The Hobbit" not in t
        assert len(fs) == 1


def test_book_details(onto):
    t = text_of(facts([ind("book_hobbit")], "Aká je cena The Hobbit?", onto))
    assert "14.90" in t and "12" in t and "1937" in t


def test_large_orders_template(onto):
    t = text_of(facts([], "Ktoré sú veľké objednávky?", onto))
    for o in ("order_001", "order_005", "order_007", "order_009"):
        assert o in t
    assert "order_002" not in t
    assert "veľké objednávky" in text_of(facts([], "show large orders", onto)).lower()


def test_orders_by_customer(onto):
    t = text_of(facts([], "Aké objednávky má Martina?", onto))
    assert "order_001" in t and "27.98" in t
    assert "order_002" not in t


def test_no_entities_no_keywords_returns_empty(onto):
    assert facts([], "Ako sa máš?", onto) == []


def test_fact_ids_are_sequential_and_carry_sparql(onto):
    fs = facts([cls("Fantasy"), ind("jrr_tolkien")], "knihy", onto)
    assert [f.id for f in fs] == ["F1", "F2"]
    assert all("SELECT" in f.sparql for f in fs)


def test_isbn_in_question_returns_book_details(onto):
    t = text_of(facts([], "Aká kniha má ISBN 9780000000003?", onto))
    assert "The Hobbit" in t and "14.90" in t
    assert facts([], "ISBN 9789999999999", onto) == []


def test_fact_texts_are_slovak(onto):
    t = text_of(facts([ind("book_hobbit")], "The Hobbit", onto))
    assert "cena 14.90 €" in t and "na sklade 12 ks" in t and "rok vydania 1937" in t
