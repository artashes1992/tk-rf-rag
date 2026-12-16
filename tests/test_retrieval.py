from tk_rag.retrieval import EXPANSION_WEIGHT, article_refs, expand_query, rewrite_question, term_spans
from tk_rag.text import tokenize


def test_article_refs():
    assert article_refs("ст. 80 и статьи 22.1, а также ст.142") == ["80", "22.1", "142"]
    assert article_refs("отпуск 28 дней") == []


def test_named_article_comes_first(retriever):
    hits = retriever.search("что говорит статья 179 о преимущественном праве", top_k=3)
    assert hits[0].article.number == "179" and hits[0].matched_by == "reference"
    assert len({h.article.number for h in hits}) == 3


def test_formal_query_finds_its_article(retriever):
    hits = retriever.search("продолжительность ежегодного основного оплачиваемого отпуска", top_k=3)
    assert hits[0].article.number == "115"


def test_repealed_articles_are_not_searched(retriever):
    hits = retriever.search("утратила силу", top_k=10)
    assert all(not h.article.repealed for h in hits)


def test_passages_are_paragraphs_of_the_article(retriever):
    for hit in retriever.search("сверхурочная работа оплата", top_k=3):
        assert hit.passages and all(p in hit.article.paragraphs for p in hit.passages)


def test_lay_words_add_formal_terms_with_lower_weight():
    weights = expand_query("меня уволили")
    formal = tokenize("расторжение")[0]
    assert weights[formal] == EXPANSION_WEIGHT
    assert weights[tokenize("уволили")[0]] == 1.0
    assert expand_query("меня уволили", expand=False).get(formal) is None


def test_rewrite_turns_lay_phrases_into_the_codes_wording():
    assert "без сохранения заработной платы" in rewrite_question("Можно ли взять отпуск за свой счет?")
    assert "восемнадцати лет" in rewrite_question("Отпуск у работников младше 18 лет")
    assert "заключение трудового договора" in rewrite_question(
        "Какие документы нужны при устройстве на работу?"
    )


def test_rewrite_drops_question_words_but_keeps_meaningful_ones():
    tokens = rewrite_question("Какие права есть, когда не платят?").split()
    assert "какие" not in tokens and "когда" not in tokens
    assert "не" in tokens


def test_rewrite_is_switchable(retriever):
    assert expand_query("отпуск за свой счет", rewrite=False).get("сохранен") is None
    top3 = [hit.article.number for hit in retriever.search("Можно ли взять отпуск за свой счет?", top_k=3)]
    assert "128" in top3


def test_term_spans_mark_words_by_stem_and_skip_stop_words():
    text = "Работа в ночное время — с 22 часов до 6 часов."
    spans = term_spans(text, set(tokenize("ночное время")) | {"в"})
    assert [text[a:b] for a, b in spans] == ["ночное", "время"]
