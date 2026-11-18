from bookstore_rag.catalog import (
    author_options, catalog_rows, filter_rows, genre_options, language_options,
)
from bookstore_rag.models import Filters


def test_rows_cover_all_books_with_details(onto):
    rows = catalog_rows(onto)
    assert len(rows) == 16
    hobbit = next(r for r in rows if r["id"] == "book_hobbit")
    assert hobbit["Názov"] == "The Hobbit" and hobbit["Cena"] == "14.90" and hobbit["Sklad"] == "12"
    assert hobbit["Autor"] == "J. R. R. Tolkien" and "jrr_tolkien" in hobbit["authors"]


def test_filters_by_genre_language_author_and_combination(onto):
    rows = catalog_rows(onto)
    ids = lambda f: {r["id"] for r in filter_rows(rows, f)}
    assert len(ids(Filters(genre="Fantasy"))) == 4
    assert len(ids(Filters(genre="Fiction"))) == 16
    assert ids(Filters(author="jrr_tolkien")) == {"book_hobbit", "book_lord_of_the_rings"}
    assert len(ids(Filters(language="SlovakLanguage"))) == 2
    assert ids(Filters(genre="Fantasy", language="SlovakLanguage")) == {"book_slovenske_rozpravky"}
    assert len(ids(Filters())) == 16


def test_option_lists_are_value_label_pairs(onto):
    assert ("Fantasy", "Fantasy") in genre_options(onto)
    assert ("Book", "Book") not in genre_options(onto)
    assert ("SlovakLanguage", "Slovak Language") in language_options(onto)
    assert ("jrr_tolkien", "J. R. R. Tolkien") in author_options(onto)
