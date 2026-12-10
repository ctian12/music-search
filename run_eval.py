"""Evaluate every system on data/queries.json with data/qrels.json, print MAP / nDCG@10 and
paired t-tests against the BM25 baseline. Usage: python run_eval.py"""
import json
import sys

sys.path.insert(0, "src")
from musicsearch.evaluate import bootstrap_ci, evaluate, holm_adjust, paired_ttest, summarize  # noqa: E402
from musicsearch.systems import build_systems  # noqa: E402

if __name__ == "__main__":
    _, systems = build_systems()
    queries = json.load(open("data/queries.json"))
    qrels = json.load(open("data/qrels.json"))

    results = {name: evaluate(r, queries, qrels) for name, r in systems.items()}
    print(f"{'system':<14}{'MAP':>8}{'nDCG@10':>10}{'  nDCG@10 95% CI':>20}{'queries':>9}")
    for name, per_q in results.items():
        s = summarize(per_q)
        lo, hi = bootstrap_ci(per_q, "ndcg@10")
        print(f"{name:<14}{s['MAP']:>8.3f}{s['nDCG@10']:>10.3f}{f'[{lo:.3f}, {hi:.3f}]':>20}{s['n_queries']:>9}")

    others = [n for n in results if n != "bm25"]
    tests = [paired_ttest(results[n], results["bm25"], "ndcg@10") for n in others]
    adjusted = holm_adjust([p for _, p in tests])
    print("\nPaired t-test vs bm25 (metric: nDCG@10); Holm = adjusted for the %d comparisons" % len(others))
    print(f"{'system':<14}{'t':>8}{'p':>8}{'Holm p':>8}")
    for name, (t, p), p_adj in zip(others, tests, adjusted):
        print(f"{name:<14}{t:>+8.2f}{p:>8.3f}{p_adj:>8.3f}")
