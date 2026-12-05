"""Tokenization shared by every retriever."""
import re
from functools import lru_cache

from nltk.stem import PorterStemmer

_stemmer = PorterStemmer()
_word = re.compile(r"[a-z0-9]+")

STOPWORDS = set(
    """a about above after again all also am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers him his how i if in into is it its
    just me more most my no nor not now of off on once only or other our out over own same
    she should so some such than that the their them then there these they this those
    through to too under until up very was we were what when where which while who whom why
    will with would you your""".split()
)


@lru_cache(maxsize=100_000)
def _stem(word: str) -> str:
    return _stemmer.stem(word)


def tokenize(text: str, stem: bool = True) -> list[str]:
    words = [w for w in _word.findall(text.lower()) if w not in STOPWORDS and len(w) > 1]
    return [_stem(w) for w in words] if stem else words
