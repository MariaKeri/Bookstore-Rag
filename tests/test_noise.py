from bookstore_rag.ingest.noise import is_noise

WIKI_REFS = ('Retrieved 15 February 2023. "Traduits en 84 langues" (https://www.lefigaro.fr). Archived '
             '(https://web.archive.org/x) from the original. Retrieved 11 October 2010. 472. "No. 61962" '
             '(https://www.thegazette.co.uk/London/issue/61962). Retrieved 3 May 2019.')
CZECH_BIB = ('Чапек 1986а: Čapek, K. O slově robot. // Čapek, K. O umění a kultuře III. Ed. Emanuel Macek. '
             'Praha: Československý spisovatel, 1986, s. 502 – 503. Хоракова 2010: Horáková, J. Robot '
             'jako robot. Praha: KLP, 2010. Цветлер 1987: Zwettler, O. Dějiny věd. Praha: SPN, 1987, s. 12.')
BULGARIAN = 'И хотя они состоят не из того же вещества, что и люди, они похожи на них. Пиесата е написана през 1920.'
PROSE_WITH_CITATIONS = ('The Hobbit opens with the famous sentence “In a hole in the ground there lived a hobbit” '
                        '(TOLKIEN, 2007, p. 3). Using such description, Tom Shippey (2001, p. 5) claims that '
                        'the tone of the book shifts from fairy tale to epic.')
BIRTH = 'J. K. Rowling CH OBE FRSL Born Joanne Rowling 31 July 1965 Yate, Gloucestershire, England.'


def test_reference_lists_are_noise():
    assert is_noise(WIKI_REFS)
    assert is_noise(CZECH_BIB)


def test_mostly_cyrillic_text_is_noise():
    assert is_noise(BULGARIAN)


def test_normal_prose_with_a_few_citations_is_kept():
    assert not is_noise(PROSE_WITH_CITATIONS)
    assert not is_noise(BIRTH)


def test_slovak_text_with_diacritics_is_kept():
    assert not is_noise("Vrcholom Dobšinského celoživotnej práce je osemzväzkové dielo Prostonárodnie slovenské povesti.")
