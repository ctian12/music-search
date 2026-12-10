"""Retrieval models. Every retriever exposes scores(query) -> np.ndarray over all docs
and search(query, k) -> [(doc_index, score), ...]. A query can be a string or a list of
already-processed tokens (used by the feedback wrapper)."""
import math
from collections import Counter

import numpy as np

from .text import tokenize


def _query_tokens(query) -> list[str]:
    return list(query) if isinstance(query, (list, tuple)) else tokenize(query)


class Retriever:
    def scores(self, query) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def search(self, query, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in top]


class BM25(Retriever):
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.docs = docs_tokens
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs_tokens]
        self.dl = np.array([len(d) for d in docs_tokens], dtype=float)
        self.avgdl = self.dl.mean()
        n = len(docs_tokens)
        df = Counter(t for d in self.tf for t in d)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for t, qtf in Counter(_query_tokens(query)).items():
            if t not in self.idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
                    out[i] += qtf * self.idf[t] * f * (self.k1 + 1) / denom
        return out


class QueryLikelihood(Retriever):
    """Unigram query likelihood with Dirichlet prior smoothing."""

    def __init__(self, docs_tokens: list[list[str]], mu: float = 1500.0):
        self.mu = mu
        self.tf = [Counter(d) for d in docs_tokens]
        self.dl = np.array([len(d) for d in docs_tokens], dtype=float)
        coll = Counter()
        for c in self.tf:
            coll.update(c)
        self.total = sum(coll.values())
        self.p_coll = {t: c / self.total for t, c in coll.items()}

    def scores(self, query) -> np.ndarray:
        q = [t for t in _query_tokens(query) if t in self.p_coll]
        out = np.zeros(len(self.tf))
        if not q:
            return out
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in q:
                s += math.log((tf.get(t, 0) + self.mu * self.p_coll[t]) / (self.dl[i] + self.mu))
            out[i] = s
        # Shift so that "no match" docs are not all identical large negatives; ranking is unchanged.
        return out - out.min()


def chunk_words(text: str, size: int = 200, stride: int = 150) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - stride, stride)]


class Dense(Retriever):
    """Embeds passage chunks with a sentence-transformers model; a document's score is the
    best-matching chunk. Needs `pip install sentence-transformers` and a model download."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, doc_texts: list[str], model_name: str = "BAAI/bge-small-en-v1.5",
                 cache_path: str | None = None):
        from pathlib import Path
        from sentence_transformers import SentenceTransformer

        # CPU is plenty for a small model and avoids crashes in PyTorch's Apple MPS backend.
        self.model = SentenceTransformer(model_name, device="cpu")
        chunks, owner = [], []
        for i, text in enumerate(doc_texts):
            for c in chunk_words(text):
                chunks.append(c)
                owner.append(i)
        self.chunks = chunks
        self.owner = np.array(owner)
        self.n_docs = len(doc_texts)
        if cache_path and Path(cache_path).exists():
            self.emb = np.load(cache_path)
        else:
            self.emb = self.model.encode(chunks, normalize_embeddings=True, show_progress_bar=True,
                                         batch_size=32)
            if cache_path:
                Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, self.emb)

    def similar(self, doc_index: int, k: int = 10) -> list[tuple[int, float]]:
        """Works whose articles are closest in meaning to one work (mean of its chunk embeddings)."""
        if not hasattr(self, "doc_emb"):
            sums = np.zeros((self.n_docs, self.emb.shape[1]))
            np.add.at(sums, self.owner, self.emb)
            self.doc_emb = sums / np.linalg.norm(sums, axis=1, keepdims=True)
        sims = self.doc_emb @ self.doc_emb[doc_index]
        sims[doc_index] = -1.0  # not the work itself
        top = np.argsort(-sims, kind="stable")[:k]
        return [(int(i), float(sims[i])) for i in top]

    def best_passage(self, query: str, doc_index: int) -> str:
        """The passage of one document that is most similar to the query (used to explain a result)."""
        qv = self.model.encode([self.QUERY_PREFIX + query], normalize_embeddings=True)[0]
        idx = np.flatnonzero(self.owner == doc_index)
        return self.chunks[idx[int(np.argmax(self.emb[idx] @ qv))]]

    def scores(self, query) -> np.ndarray:
        q = query if isinstance(query, str) else " ".join(query)
        qv = self.model.encode([self.QUERY_PREFIX + q], normalize_embeddings=True)[0]
        sims = self.emb @ qv
        out = np.full(self.n_docs, -1.0)
        np.maximum.at(out, self.owner, sims)
        return out


class Reranker(Retriever):
    """Reranks the top `depth` results of a base retriever with a cross-encoder. A document's score is
    its best-matching chunk among its first `max_chunks` chunks (the lead of the article), which keeps
    this affordable on CPU. Documents below the cutoff keep the base order, after the reranked ones."""

    def __init__(self, base: Retriever, doc_texts: list[str],
                 model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", depth: int = 20,
                 max_chunks: int = 3):
        from sentence_transformers import CrossEncoder

        self.base, self.depth = base, depth
        self.chunks = [chunk_words(t)[:max_chunks] for t in doc_texts]
        self.model = CrossEncoder(model_name, device="cpu")  # CPU: see the note in Dense
        # float32 on CPU returned NaN scores with this model on macOS (PyTorch 2.x), float64 is correct.
        self.model.model.double()

    def scores(self, query) -> np.ndarray:
        q = query if isinstance(query, str) else " ".join(query)
        base = self.base.scores(query)
        top = np.argsort(-base, kind="stable")[:self.depth]
        out = base - base.max() - 1000.0  # everything below the cutoff ranks after the reranked docs
        pairs = [(q, c) for i in top for c in self.chunks[i]]
        ce = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        assert not np.isnan(ce).any(), "cross-encoder returned NaN scores"
        pos = 0
        for i in top:
            n = len(self.chunks[i])
            out[i] = float(np.max(ce[pos:pos + n]))
            pos += n
        return out


class RRFHybrid(Retriever):
    """Reciprocal rank fusion of several retrievers."""

    def __init__(self, retrievers: list[Retriever], weights: list[float] | None = None, k: int = 60):
        self.retrievers = retrievers
        self.weights = weights or [1.0] * len(retrievers)
        self.k = k

    def scores(self, query) -> np.ndarray:
        fused = None
        for r, w in zip(self.retrievers, self.weights):
            s = r.scores(query)
            ranks = np.empty(len(s))
            ranks[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
            part = w / (self.k + ranks)
            fused = part if fused is None else fused + part
        return fused
