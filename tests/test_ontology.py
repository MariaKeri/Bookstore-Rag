def test_counts(onto):
    assert len(onto.individuals_of("Book")) == 16
    assert len(onto.individuals_of("Customer")) == 10
    assert len(onto.individuals_of("Order")) == 9


def test_transitive_subclass_expansion(onto):
    assert "book_hobbit" in onto.individuals_of("Fiction")
    assert "book_hobbit" in onto.individuals_of("Fantasy")
    assert "book_it" not in onto.individuals_of("Fantasy")


def test_classes_of_includes_ancestors(onto):
    assert {"Fantasy", "Fiction", "Book"} <= onto.classes_of("book_hobbit")
    assert {"BritishAuthor", "ForeignAuthor", "Author"} <= onto.classes_of("jrr_tolkien")


def test_label(onto):
    assert onto.label("book_hobbit") == "The Hobbit"
    assert onto.label("jrr_tolkien") == "J. R. R. Tolkien"
    assert onto.label("ScienceFiction") == "Science Fiction"


def test_label_fallback_for_lowercase_names_is_capitalized(onto):
    assert onto.label("bloomsbury") == "Bloomsbury"
    assert onto.label("english") == "English"
