import sys

sys.path.insert(0, "src")

from musicsearch.evaluate import average_precision, ndcg_at_k  # noqa: E402
from musicsearch.expand import PseudoRelevanceFeedback, expand_with_vocab  # noqa: E402
from musicsearch.retrievers import BM25, QueryLikelihood, RRFHybrid  # noqa: E402
from musicsearch.text import tokenize  # noqa: E402

TEXTS = [
    "A dark brooding piano sonata in minor key that builds slowly toward a stormy finale.",
    "A cheerful orchestral overture with bright brass fanfares and a triumphant ending.",
    "A gentle peaceful nocturne for solo piano, quiet and calm throughout.",
    "A virtuosic violin concerto with a demanding cadenza and lively rondo finale.",
]
TOKS = [tokenize(t) for t in TEXTS]


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The brooding pianos are building") == ["brood", "piano", "build"]


def test_bm25_ranks_matching_doc_first():
    assert BM25(TOKS).search("brooding piano slowly", 1)[0][0] == 0


def test_query_likelihood_ranks_matching_doc_first():
    assert QueryLikelihood(TOKS, mu=50).search("virtuosic violin cadenza", 1)[0][0] == 3


def test_hybrid_and_prf_run():
    bm25 = BM25(TOKS)
    assert RRFHybrid([bm25, QueryLikelihood(TOKS, mu=50)]).search("calm quiet piano", 1)[0][0] == 2
    assert len(PseudoRelevanceFeedback(bm25, n_docs=1, n_terms=3).search("brooding piano", 4)) == 4


def test_vocab_expansion_adds_terms():
    assert "minor" in expand_with_vocab("brooding piano")


def test_metrics():
    rels = {1: 2, 3: 1}
    assert average_precision([1, 3], rels) == 1.0
    assert ndcg_at_k([1, 3], rels) == 1.0
    assert ndcg_at_k([0, 2], rels) == 0.0
