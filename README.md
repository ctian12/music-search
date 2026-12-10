# Music Search: natural-language retrieval of classical repertoire

CS410 course project. Search classical works with plain-language descriptions such as
"a brooding piano piece that builds slowly", using the text written about each piece
(Wikipedia articles). The project compares several retrieval methods on a hand-labeled query set.

## Setup

Requires Python 3.10 or newer (tested on 3.13).

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The corpus (`data/corpus.jsonl`) is already included in the repo, so you can skip straight to Usage.
To re-download it from Wikipedia, run `python build_corpus.py`; it reads the titles in
`data/seed_titles.txt`, overwrites `data/corpus.jsonl`, and prints any titles it could not find.

Note: Wikipedia articles change over time, so a rebuilt corpus can differ slightly from the committed
one. The relevance labels (`data/qrels.json`) refer to documents by their position in the corpus file,
so if you rebuild and the set of works changes, re-check the labels. To reproduce the reported results,
use the committed corpus.

## Usage

```
python search.py "a brooding piano piece that builds slowly" --method hybrid -k 10
```

Methods: `bm25`, `ql`, `bm25+vocab`, `bm25+prf`, `dense`, `hybrid`, `hybrid+vocab`, `hybrid+rerank`.
The first run with a dense or hybrid method downloads two small models (an embedding model and, for
`hybrid+rerank`, a cross-encoder) and embeds the whole corpus. This takes about 3 minutes on CPU. The
embeddings are cached in `data/cache/`, so later runs take a few seconds (`hybrid+rerank` a few seconds
more per query).

Web interface (run from the repo root; opens in your browser):

```
streamlit run app.py
```

It has a search box, a method dropdown (default `hybrid`), and example queries. Each result can show the
passage of its article that best matches your query (chosen by the dense model, so it explains the
meaning match even when the ranking came from another method). A "More like this" button on each result lists the
works whose articles are closest in meaning to it (dense embeddings, shown with cosine similarity). Open the address
it prints (usually http://localhost:8501). The first load takes about 3 minutes while the models download
and the corpus is embedded; later loads are quick.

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
| hybrid+rerank | Top 20 of `hybrid` reranked by a cross-encoder (`ms-marco-MiniLM-L-6-v2`) over the first 3 passages of each article |

## Evaluation

```
python make_pool.py pool     # pools the top 10 from every system into data/pool.csv (keeps existing labels, adds new unlabeled rows)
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
build_corpus.py   search.py   app.py   make_pool.py   run_eval.py   analyze.py
src/musicsearch/  text.py corpus.py retrievers.py expand.py evaluate.py systems.py
data/             seed_titles.txt queries.json (+ generated corpus.jsonl, pool.csv, qrels.json, per_query.csv)
tests/            test_basic.py  (run with: python -m pytest)
```

## Results

30 queries, graded labels (0/1/2), pooled top 10 from every system. **Provisional:** the labels were drafted
by Claude and not fully human-reviewed (see above), so treat these numbers as indicative. Reproduce with
`python run_eval.py` (about 3 minutes; prints the confidence intervals and corrected p-values). The
breakdowns below come from `python analyze.py` (a few minutes; also writes `data/per_query.csv`).

| system | MAP | nDCG@10 | nDCG@10 95% CI | p vs BM25 | Holm p |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.506 | 0.602 | [0.513, 0.688] | | |
| ql | 0.533 | 0.659 | [0.577, 0.741] | 0.007 | 0.049 |
| bm25+vocab | 0.480 | 0.577 | [0.484, 0.665] | 0.427 | 0.844 |
| bm25+prf | 0.513 | 0.571 | [0.469, 0.669] | 0.206 | 0.822 |
| dense | 0.455 | 0.559 | [0.454, 0.662] | 0.387 | 0.844 |
| hybrid | 0.570 | 0.679 | [0.594, 0.762] | 0.037 | 0.184 |
| hybrid+vocab | 0.550 | 0.647 | [0.563, 0.729] | 0.281 | 0.844 |
| hybrid+rerank | 0.579 | 0.705 | [0.632, 0.776] | 0.008 | 0.049 |

Confidence intervals are percentile bootstrap over the 30 queries (10,000 resamples). p-values are paired
t-tests against BM25 on per-query nDCG@10; "Holm p" adjusts them for the 7 comparisons. Without the
correction, `ql`, `hybrid` and `hybrid+rerank` differ from BM25 at 0.05; **after Holm only `ql` and
`hybrid+rerank` do, both just under the line (0.049)**. `hybrid+rerank` vs `hybrid` is not significant
(p = 0.49, uncorrected). The intervals overlap heavily, so with 30 queries the ranking of the systems is
suggestive, not settled.

### What the comparison shows

- **Fusing lexical and dense retrieval looks helpful; neither alone is best.** Dense alone is the weakest
  system (0.559), but `hybrid` scores higher than both BM25 and dense (0.679), though after correction for
  multiple comparisons that gap to BM25 is not significant. The cross-encoder reranker adds a further small
  gain that is not significant either.
- **Dense and BM25 fail on different queries.** Dense wins big on queries phrased around genre or form
  ("virtuosic violin concerto": 0.92 vs 0.42; "a cappella sacred vocal music": 0.81 vs 0.39). BM25 wins
  where specific words matter ("impressionist music with shimmering harmonies": 0.67 vs 0.00; "opera comedy
  with disguises and clever servants": 0.91 vs 0.32; "sparse minimalist music": 0.77 vs 0.23). That
  complementarity is why fusion works.
- **Query expansion with music vocabulary did not help on average** (0.577 vs 0.602, not significant). It
  helped on vague "showpiece" queries (+0.28, +0.26) but badly hurt "a concerto for clarinet, cello, or other
  non-piano solo instrument" (-0.69), where added mood terms drowned out the instrument words. Pseudo-relevance
  feedback was also not better than plain BM25.
- **Reranking is inconsistent.** It rescued "light and playful music for children" (+0.57) but dropped "a long,
  emotionally devastating late-Romantic symphony" (-0.50). It only sees the first three passages of each article
  and was trained on web search, not music descriptions.

### Failure analysis

- **Hardest queries** (mean nDCG@10 across systems): "a brooding piano piece that builds slowly" (0.18),
  "orchestral showpiece that gradually builds ... single repeating theme" (0.25), "dazzling technical piano
  showpiece" (0.33), "calm peaceful music for studying" (0.35). These describe how music *sounds* or feels,
  which Wikipedia articles often state only indirectly, so there is little text to match.
- **By query type.** Each query in `data/queries.json` has a hand-assigned `type`: *form* (a named genre,
  form or instrument), *mood* (emotional character), *sound* (musical style or technique), or *context*
  (history, story, origin or use). Mean nDCG@10:

  | system | form (13) | context (6) | sound (6) | mood (5) |
  | --- | --- | --- | --- | --- |
  | bm25 | 0.73 | 0.64 | 0.50 | 0.35 |
  | ql | 0.82 | 0.70 | 0.52 | 0.37 |
  | bm25+vocab | 0.64 | 0.64 | 0.59 | 0.33 |
  | dense | 0.79 | 0.57 | 0.19 | 0.38 |
  | hybrid | 0.85 | 0.72 | 0.42 | 0.50 |
  | hybrid+rerank | 0.87 | 0.71 | 0.54 | 0.47 |

  Queries that name a form or instrument are easiest for every system (best 0.87), and mood queries are the
  hardest (BM25 0.35). Dense retrieval is very weak on *sound* queries (0.19, against 0.50 for BM25), for
  example "sparse minimalist music" or "impressionist music with shimmering harmonies", where specific terms
  matter. Vocabulary expansion is the only method that improves on BM25 for *sound* queries (0.59 vs 0.50) but
  it hurts *form* queries (0.64 vs 0.73), the same trade-off seen in the clarinet/cello example above. Fusion
  with BM25 rescues most of dense's *sound* weakness (0.42 for `hybrid`, 0.54 with reranking) and gives the
  best *mood* score (0.50). The groups hold 5 to 13 queries and the tags are subjective, so read these as
  patterns to investigate, not conclusions.
- **Sparse text.** Recall@10 of relevant works, split into thirds by article length (short is under about
  10,500 characters):

  | system | short | medium | long |
  | --- | --- | --- | --- |
  | bm25 | 0.49 | 0.47 | 0.62 |
  | ql | 0.63 | 0.52 | 0.57 |
  | dense | 0.37 | 0.52 | 0.65 |
  | hybrid | 0.46 | 0.57 | 0.73 |
  | hybrid+rerank | 0.51 | 0.65 | 0.65 |

  Dense retrieval is clearly worst on short articles (0.37 vs 0.65 on long), and `hybrid` also loses ground
  on them. Query likelihood with Dirichlet smoothing holds up best on short articles (0.63), a plausible
  effect of smoothing against the collection when a document has little text. We did not test this directly.
- **Pool coverage.** A relevant work that no system ranked in its top 10 never entered the labeling pool
  and counts as non-relevant, so all scores are somewhat pessimistic, and queries with few judged relevant
  works (for example q20, q26, q30) are noisy.

### Limitations

30 queries is small, so most differences between systems are within noise. Labels are LLM-drafted and only
spot-checked, which may favor LLM-like retrievers. The corpus is 206 works and Wikipedia only.
