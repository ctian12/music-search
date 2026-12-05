"""Relevance labeling workflow.

1) python make_pool.py pool          -> data/pool.csv  (top results from every system, label column empty)
2) Fill the `label` column: 0 = not relevant, 1 = relevant, 2 = highly relevant. Leave nothing blank
   for rows you want counted; anything unlabeled is treated as 0.
3) python make_pool.py qrels         -> data/qrels.json  (used by run_eval.py)
"""
import csv
import json
import sys

sys.path.insert(0, "src")
from musicsearch.systems import build_systems  # noqa: E402

POOL_DEPTH = 10


def make_pool():
    docs, systems = build_systems()
    queries = json.load(open("data/queries.json"))
    rows = []
    for q in queries:
        pooled = set()
        for retriever in systems.values():
            pooled.update(i for i, _ in retriever.search(q["text"], POOL_DEPTH))
        for i in sorted(pooled):
            rows.append({"query_id": q["id"], "query": q["text"], "doc_id": i,
                         "title": docs[i]["title"], "snippet": docs[i]["text"][:250].replace("\n", " "),
                         "label": ""})
    with open("data/pool.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows for {len(queries)} queries to data/pool.csv")


def make_qrels():
    qrels: dict[str, dict[str, int]] = {}
    for row in csv.DictReader(open("data/pool.csv")):
        if row["label"].strip() != "":
            qrels.setdefault(row["query_id"], {})[row["doc_id"]] = int(row["label"])
    json.dump(qrels, open("data/qrels.json", "w"), indent=1)
    print(f"Wrote judgments for {len(qrels)} queries to data/qrels.json")


if __name__ == "__main__":
    {"pool": make_pool, "qrels": make_qrels}[sys.argv[1]]()
