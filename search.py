"""Command-line search.
Usage: python search.py "a brooding piano piece that builds slowly" --method hybrid -k 10"""
import argparse
import sys

sys.path.insert(0, "src")
from musicsearch.systems import build_systems  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--method", default="bm25")
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()

    docs, systems = build_systems(use_dense=args.method in ("dense", "hybrid", "hybrid+vocab", "hybrid+rerank"))
    if args.method not in systems:
        sys.exit(f"Unknown or unavailable method '{args.method}'. Options: {', '.join(systems)}")
    for rank, (i, score) in enumerate(systems[args.method].search(args.query, args.k), 1):
        print(f"{rank:2d}. {docs[i]['title']}  ({score:.3f})")
