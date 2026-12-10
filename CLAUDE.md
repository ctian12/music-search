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
Do not put final numbers in the README Results section until review is done. Streamlit app (app.py) is done and tested headlessly, with best-passage display and a "More like this" button (Dense.similar). These do not change rankings, so they don't affect the labels. analyze.py (failure analysis) and the README Results section are written from the provisional labels; refresh
them if labels change after review. Still to do: demo video.

## Reranker notes
- hybrid+rerank (retrievers.Reranker) runs the cross-encoder in float64 on CPU: float32 gave NaN scores on this Mac
  and bfloat16 was 4x slower. It uses depth 20 and the first 3 chunks per article to keep run_eval.py near 3 minutes.
- make_pool.py pool now merges into an existing pool.csv (keeps labels). After adding or changing a system, run it and
  label the new rows (empty label), otherwise the new system is unfairly scored against unjudged works.

- queries.json entries have a hand-assigned `type` (form/mood/sound/context) used by analyze.py's per-type table;
  give new queries a type.
- run_eval.py reports bootstrap CIs and Holm-adjusted p-values. After Holm only ql and hybrid+rerank beat BM25;
  the README table and prose must be refreshed by hand if labels change.

## Conventions
- qrels.json keys documents by corpus position (doc_id). Rebuilding the corpus can shift ids if a title goes missing or short; the committed corpus.jsonl is the reference.
- Keep it simple and readable; this is a course project, not a library. Avoid new dependencies unless needed.
- Every retriever implements `scores(query)` and `search(query, k)`; queries can be a string or a token list.
- Unjudged documents count as non-relevant. Relevance labels are 0/1/2.
- Keep README usage steps accurate whenever commands or file names change.
- Corpus text is from Wikipedia (CC BY-SA); keep the attribution line in the README.
