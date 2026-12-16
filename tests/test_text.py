import sys
from concurrent.futures import ThreadPoolExecutor

from tk_rag import text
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


def test_stem_is_safe_to_call_from_threads():
    # The API serves requests from a thread pool; the shared Snowball stemmer
    # raised IndexError when two requests built the index at once.
    words = [a + b + c + "ованиями" for a in "бвгджзклмн" for b in "аеиоу" for c in "бвгджзклмн"]
    expected = [text._stemmer.stemWord(w) for w in words]
    text.stem.cache_clear()
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(text.stem, words * 20))
    finally:
        sys.setswitchinterval(interval)
    assert got == expected * 20
