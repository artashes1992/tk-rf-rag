"""Article retrieval: explicit article references, BM25 over articles, best passages."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass, field

from .bm25 import BM25
from .corpus import Article, Corpus
from .text import STOP_WORDS, TOKEN_RE, normalize, stem, tokenize

# "ст. 80", "статья 81", "статьи 22.1", "ст.142"
ARTICLE_REF_RE = re.compile(r"\bст(?:атья|атьи|атье|атью|атьей|\.)?\s*(\d+(?:\.\d+)*)", re.IGNORECASE)

# People ask in everyday words; the Code uses formal ones. Each pattern matches
# the start of an everyday word in the question and adds the formal terms with a
# lower weight. Written from general knowledge of the Code, before the eval set.
LAY_TERMS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(p), terms)
    for p, terms in [
        (r"\bувол|\bуход\w* с работы", "расторжение прекращение трудового договора"),
        (r"\bзарплат|\bзп\b|\bоклад", "заработная плата оплата труда"),
        (r"\bбольничн", "временная нетрудоспособность"),
        (r"\bдекрет", "отпуск по беременности и родам отпуск по уходу за ребенком"),
        (r"\bпереработ", "сверхурочная работа"),
        (r"\bотпускн", "оплата отпуска средний заработок"),
        (r"\bудален", "дистанционная работа дистанционный работник"),
        (r"\bиспытательн", "испытание при приеме на работу"),
        (r"\bсокращ", "сокращение численности или штата работников"),
        (r"\bвыговор|\bзамечани", "дисциплинарное взыскание"),
        (r"\bзадерж", "задержка выплаты заработной платы компенсация"),
        (r"\bночн", "работа в ночное время"),
        (r"\bпраздни", "нерабочие праздничные дни"),
        (r"\bкомандировк", "служебная командировка"),
        (r"\bподрост|\bнесовершеннолетн|\bшкольник", "работники в возрасте до восемнадцати лет"),
        (r"\bбеременн", "беременные женщины"),
        (r"\bпо собственному", "расторжение трудового договора по инициативе работника"),
        (r"\bотработ", "предупредить работодателя в письменной форме не позднее чем за две недели"),
        (r"\bвахт", "вахтовый метод"),
        (r"\bобед", "перерывы для отдыха и питания"),
        (r"\bматериальн", "материальная ответственность"),
        (r"\bтрудов\w* книжк", "трудовая книжка сведения о трудовой деятельности"),
        (r"\bсовмест", "работа по совместительству"),
        (r"\bвыходн", "выходные дни еженедельный непрерывный отдых"),
        (r"\bштраф", "дисциплинарные взыскания удержания из заработной платы"),
    ]
]
EXPANSION_WEIGHT = 0.5
TITLE_WEIGHT = 3

# Added after the first eval run, from the dev questions it missed (eval/questions.jsonl).
# Question words say what kind of answer is wanted, not what it is about, yet
# "какие" stems to "как" and outweighs the words that matter.
QUESTION_WORDS_RE = re.compile(
    r"\b(?:как(?:ой|ая|ое|ие|ого|ом|ому|им|их|ими)|когда|куда|где|сколько|можно|нужно|кто|почему|зачем)\b"
)
AGE_WORDS = {"14": "четырнадцати", "15": "пятнадцати", "16": "шестнадцати", "18": "восемнадцати"}
# Unlike LAY_TERMS these replace the words: "за свой счет" has nothing to match
# in the Code, and "устройство" there means a device. Each rule comes from a dev miss.
REWRITES: list[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]] = [
    (re.compile(p), repl)
    for p, repl in [
        (r"\bустр[оа]\w*\s+на\s+работу", "заключение трудового договора"),
        (r"\bприем\w*\s+на\s+работу", r"\g<0> заключение трудового договора"),
        (r"\bна\s+двух\s+работах|\bдве\s+работы|\bвтор\w*\s+работ\w*", "по совместительству"),
        (r"\bперев(?:ест|ед|ел)\w*", "перевод"),
        (r"\bмедосмотр\w*", "медицинский осмотр"),
        # The Code itself says "отстранить от работы (не допускать к работе)".
        (r"\bне\s+допуска\w*\s+к\s+работе", r"\g<0> отстранение от работы"),
        (r"\bпьян\w*", "в состоянии алкогольного опьянения"),
        (r"\bночью\b", "в ночное время"),
        (r"\bзастав\w*", "привлечение"),
        (r"\bза\s+сво\w*\s+счет\w*", "без сохранения заработной платы"),
        (r"\bинфляц\w*", "индексация рост потребительских цен"),
        (r"\b(?:за)?плат(?:ят|ит|ить|ил|или)\b", "оплата оплачивается"),
        # The Code writes ages in words: "до восемнадцати лет".
        (r"\b(14|15|16|18)(?=\s*(?:-?(?:ти|и|ми))?\s+лет)", lambda m: AGE_WORDS[m.group(1)]),
        (r"\bкуда\s+(?:обра[тщ]|жал|пожал)\w*", "защита трудовых прав"),
    ]
]


@dataclass(frozen=True)
class Hit:
    article: Article
    score: float
    passages: list[str] = field(default_factory=list)
    matched_by: str = "bm25"  # "hybrid" in hybrid mode, "reference" when the question names the article


def article_refs(question: str) -> list[str]:
    return [m.group(1) for m in ARTICLE_REF_RE.finditer(question)]


def term_spans(text: str, terms: Collection[str]) -> list[list[int]]:
    """Character spans of the words in text whose stems are query terms, for highlighting."""
    norm = normalize(text)
    if len(norm) != len(text):  # lower() changed the length, the offsets would be off
        return []
    return [
        list(m.span())
        for m in TOKEN_RE.finditer(norm)
        if m.group() not in STOP_WORDS and stem(m.group()) in terms
    ]


def rewrite_question(question: str) -> str:
    text = normalize(question)
    for pattern, repl in REWRITES:
        text = pattern.sub(repl, text)
    return QUESTION_WORDS_RE.sub(" ", text)


def expand_query(question: str, expand: bool = True, rewrite: bool = True) -> Counter[str]:
    if rewrite:
        question = rewrite_question(question)
    weights: Counter[str] = Counter()
    for token in tokenize(question):
        weights[token] += 1.0
    if expand:
        text = normalize(question)
        for pattern, terms in LAY_TERMS:
            if pattern.search(text):
                for token in tokenize(terms):
                    if token not in weights:
                        weights[token] = EXPANSION_WEIGHT
    return weights


class Retriever:
    method = "bm25"  # what Hit.matched_by says for ranked results

    def __init__(
        self, corpus: Corpus, expand: bool = True, rewrite: bool = True, title_weight: int = TITLE_WEIGHT
    ) -> None:
        self.corpus = corpus
        self.expand = expand
        self.rewrite = rewrite
        self.articles = [a for a in corpus.articles if not a.repealed]
        self.bm25 = BM25(
            tokenize(a.title) * title_weight + tokenize(a.chapter) + tokenize(a.text) for a in self.articles
        )

    def query_terms(self, question: str) -> Counter[str]:
        """Stems the question is searched by, with their weights."""
        return expand_query(question, self.expand, self.rewrite)

    def reference_hits(self, question: str, passages: int) -> list[Hit]:
        """Articles the question names ("ст. 81"), in the order named."""
        hits: list[Hit] = []
        for number in article_refs(question):
            article = self.corpus.get(number)
            if article and all(h.article.number != article.number for h in hits):
                hits.append(Hit(article, float("inf"), article.paragraphs[:passages], "reference"))
        return hits

    def search(self, question: str, top_k: int = 5, passages: int = 2) -> list[Hit]:
        hits = self.reference_hits(question, passages)
        seen = {h.article.number for h in hits}
        query = self.query_terms(question)
        for index, score in self.bm25.top(query, top_k + len(seen)):
            article = self.articles[index]
            if article.number in seen:
                continue
            seen.add(article.number)
            hits.append(
                Hit(article, round(score, 3), self.best_passages(article, query, passages), self.method)
            )
        return hits[:top_k]

    def paragraph_scores(self, article: Article, query: Counter[str]) -> list[float]:
        """For each paragraph, the summed weight and idf of the query terms it contains."""
        return [
            sum(w * self.bm25.idf.get(t, 0.0) for t, w in query.items() if t in tokens)
            for tokens in (set(tokenize(paragraph)) for paragraph in article.paragraphs)
        ]

    def best_passages(self, article: Article, query: Counter[str], limit: int) -> list[str]:
        paragraphs = article.paragraphs
        scores = self.paragraph_scores(article, query)
        best = sorted(((s, position) for position, s in enumerate(scores) if s > 0), reverse=True)[:limit]
        if not best:
            return paragraphs[:limit]
        return [paragraphs[position] for _, position in sorted(best, key=lambda pair: pair[1])]
