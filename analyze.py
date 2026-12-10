"""Failure analysis on top of run_eval.py: per-query scores, biggest wins and losses between systems,
and recall of relevant works by article length (the sparse-text question).
Usage: python analyze.py   (takes a few minutes; prints a report and writes data/per_query.csv)"""
import csv
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from musicsearch.evaluate import evaluate, paired_ttest  # noqa: E402
from musicsearch.systems import build_systems  # noqa: E402

K = 10

if __name__ == "__main__":
    docs, systems = build_systems()
    queries = json.load(open("data/queries.json"))
    qrels = json.load(open("data/qrels.json"))
    text = {q["id"]: q["text"] for q in queries}
    results = {n: evaluate(r, queries, qrels) for n, r in systems.items()}
    names = list(systems)

    with open("data/per_query.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "query"] + [f"ndcg@10 {n}" for n in names])
        for qid in sorted(results["bm25"]):
            w.writerow([qid, text[qid]] + [f"{results[n][qid]['ndcg@10']:.3f}" for n in names])

    def diff_table(a, b, title, n=5):
        d = sorted(((results[a][q]["ndcg@10"] - results[b][q]["ndcg@10"], q) for q in results[a]), reverse=True)
        print(f"\n== {title}: {a} minus {b} (nDCG@10) ==")
        for label, rows in (("largest gains", d[:n]), ("largest losses", d[-n:][::-1])):
            print(f"-- {label}")
            for delta, q in rows:
                print(f"  {delta:+.2f}  {q} {text[q]}  ({a} {results[a][q]['ndcg@10']:.2f}, {b} {results[b][q]['ndcg@10']:.2f})")

    diff_table("dense", "bm25", "dense vs lexical")
    diff_table("hybrid+rerank", "hybrid", "reranking")
    diff_table("bm25+vocab", "bm25", "vocabulary expansion")

    print("\n== paired t-test, hybrid+rerank vs hybrid (nDCG@10) ==")
    t, p = paired_ttest(results["hybrid+rerank"], results["hybrid"], "ndcg@10")
    print(f"t={t:+.2f} p={p:.3f}")

    print(f"\n== hardest queries (mean nDCG@10 over all systems) ==")
    mean_q = sorted((np.mean([results[n][q]["ndcg@10"] for n in names]), q) for q in results["bm25"])
    for m, q in mean_q[:6]:
        print(f"  {m:.2f}  {q} {text[q]}")

    # Query types (tags in queries.json, assigned by hand): which method wins for which kind of query?
    qtype = {q["id"]: q.get("type", "?") for q in queries}
    types = sorted(set(qtype.values()))
    print("\n== mean nDCG@10 by query type ==")
    print(f"{'system':<15}" + "".join(f"{t:>10}" for t in types))
    for n in names:
        print(f"{n:<15}" + "".join(
            f"{np.mean([results[n][q]['ndcg@10'] for q in results[n] if qtype[q] == t]):>10.2f}" for t in types))
    print(f"{'(n queries)':<15}" + "".join(f"{sum(1 for q in results['bm25'] if qtype[q] == t):>10d}" for t in types))

    # Sparse text: are relevant works with short articles missed more often?
    length = np.array([len(d["text"]) for d in docs])
    rel = [(q, int(d)) for q, r in qrels.items() for d, v in r.items() if v > 0]
    lens = np.array([length[d] for _, d in rel])
    cuts = np.quantile(lens, [1 / 3, 2 / 3])
    bins = [("short", lens <= cuts[0]), ("medium", (lens > cuts[0]) & (lens <= cuts[1])), ("long", lens > cuts[1])]
    print(f"\n== recall@{K} of relevant works by article length (thirds of the {len(rel)} relevant pairs) ==")
    print(f"article length (chars): short <= {cuts[0]:.0f}, medium <= {cuts[1]:.0f}, long above")
    top = {n: {q: {i for i, _ in systems[n].search(text[q], K)} for q in qrels} for n in names}
    print(f"{'system':<15}" + "".join(f"{b:>9}" for b, _ in bins))
    for n in names:
        hit = np.array([d in top[n][q] for q, d in rel])
        print(f"{n:<15}" + "".join(f"{hit[m].mean():>9.2f}" for _, m in bins))
    print(f"{'(n pairs)':<15}" + "".join(f"{m.sum():>9d}" for _, m in bins))
    shortest = sorted(((length[i], docs[i]["title"]) for i in range(len(docs))))[:8]
    print("shortest articles:", "; ".join(f"{t} ({n})" for n, t in shortest))
