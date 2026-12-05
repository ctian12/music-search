"""Fetch the Wikipedia articles listed in data/seed_titles.txt into data/corpus.jsonl.
Usage: python build_corpus.py"""
import sys

sys.path.insert(0, "src")
from musicsearch.corpus import build_corpus  # noqa: E402

if __name__ == "__main__":
    build_corpus("data/seed_titles.txt", "data/corpus.jsonl")
