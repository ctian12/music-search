# Project context for Claude Code

CS410 (UIUC, Fall 2026) final project. Solo project by Chungtai. Final deadline is Thursday Dec 10, 2026:
public GitHub repo with code and documentation, plus a demo video on Illinois Media Space. Links get added
to the TextData proposal post, then the #report hashtag. Grading is mostly completion, but 10 points of the
presentation grade come from graders running the software, so a fresh clone must work from the README alone.

## What it is
Natural-language search over classical works (e.g. "a brooding piano piece that builds slowly"), retrieving
from Wikipedia article text only (no lyrics, no audio). The point of the project is comparing retrieval
methods on a hand-labeled query set: BM25, query likelihood with Dirichlet smoothing, dense embeddings,
reciprocal rank fusion hybrid, music-vocabulary query expansion vs Rocchio-style pseudo-relevance feedback.
Metrics: MAP and nDCG@10, paired t-test against BM25. Classical only; jazz is out of scope.

## Layout
- `src/musicsearch/`: text.py (tokenizer), corpus.py (Wikipedia fetch), retrievers.py, expand.py,
  evaluate.py, systems.py (builds all systems; shared by the scripts)
- Scripts at repo root: build_corpus.py, search.py, app.py (Streamlit UI), make_pool.py, run_eval.py
- `data/`: seed_titles.txt, queries.json, then generated corpus.jsonl, pool.csv, qrels.json
- `tests/test_basic.py`; run with `python -m pytest`

## Status
Corpus built (206 works from data/seed_titles.txt). Dense retriever works (forced to CPU; MPS crashed). queries.json
has 30 queries. data/pool.csv is pre-labeled by Claude from titles and snippets, qrels.json generated, run_eval.py
runs end to end. Labels are NOT fully human-reviewed (author spot-checked snippets, found nothing wrong); the
`reviewed` column in pool.csv is still empty. Come back to this: review borderline 1-vs-2 labels and weak queries
(q20, q26, q30 have few relevant works), make run_eval.py report reviewed-only results, then re-run.
Do not put final numbers in the README Results section until review is done. Streamlit app (app.py) is done and tested headlessly. Still to do:
README Results section and failure analysis, demo video.

## Conventions
- Keep it simple and readable; this is a course project, not a library. Avoid new dependencies unless needed.
- Every retriever implements `scores(query)` and `search(query, k)`; queries can be a string or a token list.
- Unjudged documents count as non-relevant. Relevance labels are 0/1/2.
- Keep README usage steps accurate whenever commands or file names change.
- Corpus text is from Wikipedia (CC BY-SA); keep the attribution line in the README.
