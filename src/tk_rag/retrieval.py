"""Article retrieval: explicit article references, BM25 over articles, best passages."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .bm25 import BM25
from .corpus import Article, Corpus
from .text import normalize, tokenize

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


@dataclass(frozen=True)
class Hit:
    article: Article
    score: float
    passages: list[str] = field(default_factory=list)
    matched_by: str = "bm25"  # "reference" when the question names the article


def article_refs(question: str) -> list[str]:
    return [m.group(1) for m in ARTICLE_REF_RE.finditer(question)]


def expand_query(question: str, expand: bool = True) -> Counter[str]:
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
    def __init__(self, corpus: Corpus, expand: bool = True, title_weight: int = TITLE_WEIGHT) -> None:
        self.corpus = corpus
        self.expand = expand
        self.articles = [a for a in corpus.articles if not a.repealed]
        self.bm25 = BM25(
            tokenize(a.title) * title_weight + tokenize(a.chapter) + tokenize(a.text) for a in self.articles
        )

    def search(self, question: str, top_k: int = 5, passages: int = 2) -> list[Hit]:
        hits: list[Hit] = []
        seen: set[str] = set()
        for number in article_refs(question):
            article = self.corpus.get(number)
            if article and article.number not in seen:
                seen.add(article.number)
                hits.append(Hit(article, float("inf"), article.paragraphs[:passages], "reference"))

        query = expand_query(question, self.expand)
        for index, score in self.bm25.top(query, top_k + len(seen)):
            article = self.articles[index]
            if article.number in seen:
                continue
            seen.add(article.number)
            hits.append(Hit(article, round(score, 3), self.best_passages(article, query, passages)))
        return hits[:top_k]

    def best_passages(self, article: Article, query: Counter[str], limit: int) -> list[str]:
        paragraphs = article.paragraphs
        scored = []
        for position, paragraph in enumerate(paragraphs):
            tokens = set(tokenize(paragraph))
            score = sum(w * self.bm25.idf.get(t, 0.0) for t, w in query.items() if t in tokens)
            if score > 0:
                scored.append((score, position))
        best = sorted(scored, reverse=True)[:limit]
        if not best:
            return paragraphs[:limit]
        return [paragraphs[position] for _, position in sorted(best, key=lambda pair: pair[1])]
