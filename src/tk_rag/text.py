"""Text normalization for Russian legal text: tokens, stop words and stems."""

from __future__ import annotations

import re
import threading
from functools import lru_cache

import snowballstemmer

TOKEN_RE = re.compile(r"\d+(?:\.\d+)*|[a-zа-я]+")

# Function words that carry no meaning for search. Kept short on purpose:
# words like "не", "без" or "после" change the legal meaning and stay.
STOP_WORDS = frozenset(
    """
    а в во да для до же за и из или им их к как ко ли на над о об от по под
    при про с со так то у что чтобы это эта этот эти который которая которое
    которые его ее её их ей ему ним них нем ней она оно они он мы вы я ты
    быть был была были будет есть ли бы же уже еще ещё также либо
    """.split()  # noqa: SIM905 - a word list reads better as text
)

_stemmer = snowballstemmer.stemmer("russian")


def normalize(text: str) -> str:
    return text.lower().replace("ё", "е")


# A Snowball stemmer keeps state between calls, so threads must not share it
# unguarded: the web server answers requests from a thread pool.
_stemmer_lock = threading.Lock()


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    if word[0].isdigit():
        return word
    with _stemmer_lock:
        return _stemmer.stemWord(word)


def tokenize(text: str) -> list[str]:
    """Lowercase, split, drop stop words and stem.

    Article numbers such as "22.1" stay whole tokens.
    """
    return [stem(tok) for tok in TOKEN_RE.findall(normalize(text)) if tok not in STOP_WORDS]
