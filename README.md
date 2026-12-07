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

## Usage

```
python search.py "a brooding piano piece that builds slowly" --method hybrid -k 10
```

Methods: `bm25`, `ql`, `bm25+vocab`, `bm25+prf`, `dense`, `hybrid`, `hybrid+vocab`.
The first run with a dense method downloads a small embedding model and embeds the whole corpus
(about 2 minutes on CPU), then caches the embeddings in `data/cache/`; later runs take a few seconds.

Web interface (run from the repo root; opens in your browser):

```
streamlit run app.py
```

It has a search box, a method dropdown (default `hybrid`), and example queries. The first load takes
a couple of minutes while the embedding model downloads and the corpus is embedded.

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

Queries live in `data/queries.json` (30 queries). Unjudged documents count as non-relevant.

### How the relevance labels were made

The labels in `data/pool.csv` and `data/qrels.json` were first drafted by Claude (an LLM) from the
work titles and article snippets, then spot-checked by the author. They are **not yet fully
human-reviewed**: the author checked the snippets and found no clear errors, but is not familiar with
most of the pieces, and some snippets say little about the query. Reviewed rows are marked with an `x`
in the `reviewed` column of `pool.csv`. Because an LLM drafted the labels, they may favor retrieval
methods that behave like an LLM (such as the dense retriever), so treat small differences with caution.

Known weak spots: some queries have only a few relevant works in the pool (for example q20, q26, q30),
and well-matching works that no system retrieved in its top 10 count as non-relevant.

## Layout

```
build_corpus.py   search.py   app.py   make_pool.py   run_eval.py
src/musicsearch/  text.py corpus.py retrievers.py expand.py evaluate.py systems.py
data/             seed_titles.txt queries.json (+ generated corpus.jsonl, pool.csv, qrels.json)
tests/            test_basic.py  (run with: python -m pytest)
```

## Results

TODO: paste the table from `run_eval.py` and a short failure analysis here.
