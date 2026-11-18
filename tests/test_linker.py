from bookstore_rag.linker import link, normalize
from tests.conftest import SYNONYMS


def names(text, onto, **kw):
    return {e.name for e in link(text, onto, SYNONYMS, **kw)}


def test_normalize_strips_diacritics_and_case():
    assert normalize("ČAPEK Šťastie") == "capek stastie"


def test_links_author_with_diacritics(onto):
    assert "karel_capek" in names("Čo napísal Karel Čapek?", onto)


def test_links_author_without_diacritics_and_any_case(onto):
    assert "karel_capek" in names("CAPEK", onto)
    assert "karel_capek" in names("capek", onto)


def test_links_class_via_synonym(onto):
    found = link("krimi knihy", onto, SYNONYMS)
    assert any(e.name == "Crime" and e.kind == "class" for e in found)


def test_links_title_and_class_by_name(onto):
    assert "book_hobbit" in names("The Hobbit", onto)
    assert "Fantasy" in names("fantasy", onto)


def test_short_title_does_not_match_ordinary_word(onto):
    assert "book_it" not in names("I think it works", onto)
    assert {"book_it", "stephen_king"} <= names("Stephen King wrote It", onto)


def test_generic_root_classes_are_not_linked(onto):
    assert names("the order of the book and the author", onto) == set()


def test_strict_mode_needs_capitalized_surname(onto):
    assert "stephen_king" not in names("the king of the castle", onto, strict=True)
    assert "stephen_king" in names("Tolkien and King", onto, strict=True)
    assert "stephen_king" in names("the king of the castle", onto)  # query mode


def test_entity_fields(onto):
    e = next(e for e in link("Tolkien", onto, SYNONYMS) if e.name == "jrr_tolkien")
    assert e.kind == "individual" and e.label == "J. R. R. Tolkien"


def test_sentence_initial_short_title_or_class_is_not_linked(onto):
    assert "book_it" not in names("It is a nice day, what do you have?", onto)
    assert "Art" not in names("Tolkien was born in 1892. Art was his hobby.", onto)
    assert "book_it" in names("Aká je cena knihy It od Stephena Kinga?", onto)


def test_strict_short_title_needs_its_author_in_same_text(onto):
    text = "The Hobbit is a children's novel by Tolkien, and It sold well."
    assert "book_it" not in names(text, onto, strict=True)
    assert "book_it" in names("Stephen King wrote It in 1986.", onto, strict=True)
