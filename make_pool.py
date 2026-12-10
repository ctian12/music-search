"""Relevance labeling workflow.

1) python make_pool.py pool          -> data/pool.csv  (top results from every system, label column empty).
   If pool.csv already exists, existing labels are kept and only new, unlabeled rows are added
   (for example after adding a system). New rows have an empty label until you fill them in.
2) Fill the `label` column: 0 = not relevant, 1 = relevant, 2 = highly relevant. Leave nothing blank
   for rows you want counted; anything unlabeled is treated as 0.
3) python make_pool.py qrels         -> data/qrels.json  (used by run_eval.py)
"""
import csv
import json
import sys
from pathlib import Path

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
    fields = ["query_id", "query", "doc_id", "title", "snippet", "label", "reviewed"]
    old = {}
    if Path("data/pool.csv").exists():
        old = {(r["query_id"], r["doc_id"]): r for r in csv.DictReader(open("data/pool.csv"))}
    new_rows = 0
    for r in rows:
        key = (r["query_id"], str(r["doc_id"]))
        if key in old:
            r["label"], r["reviewed"] = old[key]["label"], old[key].get("reviewed", "")
        else:
            r["reviewed"] = ""
            new_rows += bool(old)
    for key, r in old.items():  # keep judged rows that no system currently retrieves
        if not any(key == (x["query_id"], str(x["doc_id"])) for x in rows):
            rows.append({k: r.get(k, "") for k in fields})
    rows.sort(key=lambda r: (r["query_id"], int(r["doc_id"])))
    with open("data/pool.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows for {len(queries)} queries to data/pool.csv"
          + (f" ({new_rows} new unlabeled rows)" if old else ""))


def make_qrels():
    qrels: dict[str, dict[str, int]] = {}
    for row in csv.DictReader(open("data/pool.csv")):
        if row["label"].strip() != "":
            qrels.setdefault(row["query_id"], {})[row["doc_id"]] = int(row["label"])
    json.dump(qrels, open("data/qrels.json", "w"), indent=1)
    print(f"Wrote judgments for {len(qrels)} queries to data/qrels.json")


if __name__ == "__main__":
    {"pool": make_pool, "qrels": make_qrels}[sys.argv[1]]()
