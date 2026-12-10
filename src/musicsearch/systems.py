"""Builds all retrieval systems from the corpus so the CLI, pooling and evaluation share one setup."""
from .corpus import load_corpus
from .expand import PseudoRelevanceFeedback, VocabExpanded
from .retrievers import BM25, QueryLikelihood, Reranker, RRFHybrid
from .text import tokenize

CORPUS_PATH = "data/corpus.jsonl"
DENSE_CACHE = "data/cache/dense_embeddings.npy"


def build_systems(corpus_path: str = CORPUS_PATH, use_dense: bool = True):
    """Returns (docs, {name: retriever}). Dense/hybrid are skipped if use_dense is False
    or sentence-transformers is not installed."""
    docs = load_corpus(corpus_path)
    toks = [tokenize(d["title"] + " " + d["text"]) for d in docs]
    bm25 = BM25(toks)
    ql = QueryLikelihood(toks)
    systems = {
        "bm25": bm25,
        "ql": ql,
        "bm25+vocab": VocabExpanded(bm25),
        "bm25+prf": PseudoRelevanceFeedback(bm25),
    }
    if use_dense:
        try:
            from .retrievers import Dense

            dense = Dense([d["title"] + ". " + d["text"] for d in docs], cache_path=DENSE_CACHE)
            systems["dense"] = dense
            systems["hybrid"] = RRFHybrid([bm25, dense])
            systems["hybrid+vocab"] = RRFHybrid([VocabExpanded(bm25), VocabExpanded(dense)])
            systems["hybrid+rerank"] = Reranker(systems["hybrid"], [d["title"] + ". " + d["text"] for d in docs])
        except ImportError:
            print("sentence-transformers not installed; skipping dense and hybrid systems.")
    return docs, systems
