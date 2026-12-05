# Music Search: natural-language retrieval of classical repertoire

CS410 course project. Search classical works with plain-language descriptions such as
"a brooding piano piece that builds slowly", using the text written about each piece
(Wikipedia articles). The project compares several retrieval methods on a hand-labeled query set.

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python build_corpus.py        # downloads the Wikipedia articles listed in data/seed_titles.txt
```

`build_corpus.py` writes `data/corpus.jsonl` and prints any titles it could not find.
Edit the contact address in `src/musicsearch/corpus.py` first (Wikipedia asks for one).

## Usage

```
python search.py "a brooding piano piece that builds slowly" --method hybrid -k 10
```

Methods: `bm25`, `ql`, `bm25+vocab`, `bm25+prf`, `dense`, `hybrid`, `hybrid+vocab`.
The first run with a dense method downloads a small embedding model and caches embeddings
in `data/cache/`.

## Systems

| name | description |
| --- | --- |
| bm25 | BM25 baseline (k1=1.2, b=0.75) |
| ql | Query likelihood, Dirichlet smoothing (mu=1500) |
| bm25+vocab | BM25 with a hand-built music vocabulary expansion (`src/musicsearch/expand.py`) |
| bm25+prf | BM25 with Rocchio-style pseudo-relevance feedback |
| dense | bge-small embeddings over 200-word passages, best passage per work |
| hybrid | Reciprocal rank fusion of BM25 and dense |
| hybrid+vocab | Reciprocal rank fusion with vocabulary expansion on both |

## Evaluation

```
python make_pool.py pool     # pools the top 10 from every system into data/pool.csv
# label the `label` column: 0 = not relevant, 1 = relevant, 2 = highly relevant
python make_pool.py qrels    # converts the labels to data/qrels.json
python run_eval.py           # MAP, nDCG@10, and paired t-tests against BM25
```

Queries live in `data/queries.json`. Unjudged documents count as non-relevant.

## Layout

```
build_corpus.py   search.py   make_pool.py   run_eval.py
src/musicsearch/  text.py corpus.py retrievers.py expand.py evaluate.py systems.py
data/             seed_titles.txt queries.json (+ generated corpus.jsonl, pool.csv, qrels.json)
tests/            test_basic.py  (run with: python -m pytest)
```

## Results

TODO: paste the table from `run_eval.py` and a short failure analysis here.
