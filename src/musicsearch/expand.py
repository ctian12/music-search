"""Query expansion: a hand-built music vocabulary, and pseudo-relevance feedback (Rocchio-style)."""
import math
from collections import Counter

import numpy as np

from .retrievers import BM25, Retriever, _query_tokens
from .text import tokenize

# Edit and extend this. Keys are matched against the query's words (unstemmed, lowercase).
MOOD_TERMS = {
    "brooding": ["dark", "minor", "somber", "melancholy", "slow", "brooding"],
    "melancholy": ["sad", "sorrow", "minor", "elegiac", "lament"],
    "sad": ["sorrow", "grief", "mournful", "minor", "lament"],
    "joyful": ["happy", "bright", "exuberant", "major", "lively", "celebratory"],
    "happy": ["joyful", "bright", "cheerful", "major", "lively"],
    "calm": ["gentle", "peaceful", "serene", "quiet", "slow", "tranquil"],
    "peaceful": ["calm", "gentle", "serene", "quiet", "tranquil"],
    "dramatic": ["intense", "powerful", "tempestuous", "passionate", "climax"],
    "energetic": ["fast", "rhythmic", "vigorous", "driving", "allegro", "presto"],
    "romantic": ["lyrical", "expressive", "passionate", "tender", "romantic"],
    "haunting": ["eerie", "ghostly", "mysterious", "dark", "sparse"],
    "triumphant": ["heroic", "majestic", "fanfare", "victorious", "grand"],
    "playful": ["lighthearted", "humorous", "scherzo", "whimsical", "witty"],
    "slow": ["adagio", "largo", "lento", "andante"],
    "fast": ["allegro", "presto", "vivace", "rapid", "virtuosic"],
    "piano": ["pianist", "keyboard"],
    "orchestral": ["orchestra", "symphony", "symphonic"],
}


def expand_with_vocab(query: str, vocab: dict[str, list[str]] = MOOD_TERMS, max_added: int = 8) -> str:
    words = tokenize(query, stem=False)
    added: list[str] = []
    for w in words:
        for extra in vocab.get(w, []):
            if extra not in words and extra not in added:
                added.append(extra)
    return query + " " + " ".join(added[:max_added]) if added else query


class VocabExpanded(Retriever):
    def __init__(self, base: Retriever, vocab: dict[str, list[str]] = MOOD_TERMS, max_added: int = 8):
        self.base, self.vocab, self.max_added = base, vocab, max_added

    def scores(self, query):
        q = query if isinstance(query, str) else " ".join(query)
        return self.base.scores(expand_with_vocab(q, self.vocab, self.max_added))


class PseudoRelevanceFeedback(Retriever):
    """Rocchio-style PRF on top of BM25: take the top n_docs, score their terms by
    tf * idf, and append the best n_terms to the query (original terms keep weight via repetition)."""

    def __init__(self, base: BM25, n_docs: int = 5, n_terms: int = 10, orig_weight: int = 2):
        self.base, self.n_docs, self.n_terms, self.orig_weight = base, n_docs, n_terms, orig_weight

    def scores(self, query):
        q = _query_tokens(query)
        first = self.base.scores(q)
        top = np.argsort(-first, kind="stable")[: self.n_docs]
        weights: Counter = Counter()
        for i in top:
            dl = self.base.dl[i]
            for t, f in self.base.tf[i].items():
                weights[t] += (f / dl) * self.base.idf[t]
        for t in set(q):
            weights.pop(t, None)
        new_terms = [t for t, _ in weights.most_common(self.n_terms)]
        return self.base.scores(q * self.orig_weight + new_terms)
