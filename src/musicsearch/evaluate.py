"""Metrics. qrels[query_id][doc_id] = graded relevance (0, 1, 2). Unjudged docs count as 0."""
import math

import numpy as np
from scipy import stats


def average_precision(ranked: list[int], rels: dict[int, int]) -> float:
    total_rel = sum(1 for r in rels.values() if r > 0)
    if total_rel == 0:
        return 0.0
    hits, score = 0, 0.0
    for rank, d in enumerate(ranked, 1):
        if rels.get(d, 0) > 0:
            hits += 1
            score += hits / rank
    return score / total_rel


def ndcg_at_k(ranked: list[int], rels: dict[int, int], k: int = 10) -> float:
    dcg = sum((2 ** rels.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(retriever, queries: list[dict], qrels: dict, depth: int = 20) -> dict[str, dict[str, float]]:
    """Returns {query_id: {"ap": ..., "ndcg@10": ...}} for queries that have judgments."""
    out = {}
    for q in queries:
        rels = {int(d): int(r) for d, r in qrels.get(q["id"], {}).items()}
        if not rels:
            continue
        ranked = [i for i, _ in retriever.search(q["text"], depth)]
        out[q["id"]] = {"ap": average_precision(ranked, rels), "ndcg@10": ndcg_at_k(ranked, rels, 10)}
    return out


def summarize(per_query: dict[str, dict[str, float]]) -> dict[str, float]:
    return {
        "MAP": float(np.mean([m["ap"] for m in per_query.values()])),
        "nDCG@10": float(np.mean([m["ndcg@10"] for m in per_query.values()])),
        "n_queries": len(per_query),
    }


def paired_ttest(a: dict, b: dict, metric: str = "ap") -> tuple[float, float]:
    """Paired t-test over the queries both systems were scored on. Returns (t, p)."""
    ids = sorted(set(a) & set(b))
    x = [a[i][metric] for i in ids]
    y = [b[i][metric] for i in ids]
    res = stats.ttest_rel(x, y)
    return float(res.statistic), float(res.pvalue)


def bootstrap_ci(per_query: dict, metric: str, n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of a metric, resampling queries."""
    vals = np.array([m[metric] for m in per_query.values()])
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate), in the input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()
