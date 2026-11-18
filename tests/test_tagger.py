from bookstore_rag.ingest.tagger import tag
from bookstore_rag.models import Chunk
from tests.conftest import SYNONYMS


def one(text):
    return Chunk("c1", "a.pdf", 1, text)


def test_tags_include_entities_classes_and_ancestors(onto):
    out = tag([one("J. R. R. Tolkien napísal The Hobbit.")], onto, SYNONYMS)
    assert {"jrr_tolkien", "BritishAuthor", "Author",
            "book_hobbit", "Fantasy", "Fiction", "Book"} <= set(out[0].tags)


def test_linked_class_adds_its_ancestors(onto):
    out = tag([one("Obľúbim si dobré krimi.")], onto, SYNONYMS)
    assert {"Crime", "Fiction", "Book"} <= set(out[0].tags)


def test_text_without_entities_has_no_tags(onto):
    assert tag([one("Dnes je pekne počasie.")], onto, SYNONYMS)[0].tags == []


def test_tags_are_sorted_and_unique(onto):
    t = tag([one("Tolkien. Tolkien. The Hobbit. The Hobbit.")], onto, SYNONYMS)[0].tags
    assert t == sorted(set(t))


def test_tagging_uses_strict_mode_for_surnames(onto):
    assert tag([one("the king of the castle")], onto, SYNONYMS)[0].tags == []


def test_book_mention_adds_its_author_and_language_classes(onto):
    t = set(tag([one("The Hobbit is a classic.")], onto, SYNONYMS)[0].tags)
    assert {"jrr_tolkien", "EnglishLanguage"} <= t


def test_pronoun_it_in_english_text_does_not_tag_horror(onto):
    t = tag([one("The Hobbit is a children's novel. It was published in 1937.")], onto, SYNONYMS)[0].tags
    assert "book_it" not in t and "Horror" not in t
