from tk_rag.text import tokenize


def test_stems_inflected_forms_to_one_token():
    assert tokenize("отпуска")[0] == tokenize("отпуском")[0] == tokenize("отпуск")[0]


def test_keeps_article_numbers_whole():
    assert "22.1" in tokenize("статья 22.1 кодекса")


def test_drops_stop_words_but_keeps_negation():
    tokens = tokenize("можно ли не выходить на работу")
    assert "не" in tokens
    assert "на" not in tokens and "ли" not in tokens


def test_yo_is_folded_to_e():
    assert tokenize("ребёнок") == tokenize("ребенок")
