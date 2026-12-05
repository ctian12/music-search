"""Evaluate every system on data/queries.json with data/qrels.json, print MAP / nDCG@10 and
paired t-tests against the BM25 baseline. Usage: python run_eval.py"""
import json
import sys

sys.path.insert(0, "src")
from musicsearch.evaluate import evaluate, paired_ttest, summarize  # noqa: E402
from musicsearch.systems import build_systems  # noqa: E402

if __name__ == "__main__":
    _, systems = build_systems()
    queries = json.load(open("data/queries.json"))
    qrels = json.load(open("data/qrels.json"))

    results = {name: evaluate(r, queries, qrels) for name, r in systems.items()}
    print(f"{'system':<14}{'MAP':>8}{'nDCG@10':>10}{'queries':>9}")
    for name, per_q in results.items():
        s = summarize(per_q)
        print(f"{name:<14}{s['MAP']:>8.3f}{s['nDCG@10']:>10.3f}{s['n_queries']:>9}")

    print("\nPaired t-test vs bm25 (metric: nDCG@10)")
    for name, per_q in results.items():
        if name != "bm25":
            t, p = paired_ttest(per_q, results["bm25"], "ndcg@10")
            print(f"{name:<14} t={t:+.2f}  p={p:.3f}")
