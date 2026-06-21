# InterviewLens

Semantic search over customer interview transcripts. I built this as a work sample
for the Great Question AI engineering internship, based on the first project on your
list (search across lots of interview hours).

I didn't just want to do "embeddings + cosine similarity" since that felt too generic.
I tried to focus on a few things that I think make search over *research interviews*
specifically harder, and added a small eval to check whether my choices actually help.

```bash
pip install numpy sentence-transformers   # core (downloads a small model on first run)
python scripts/run_eval.py                 # prints the eval table below
python scripts/run_search.py "where did users get frustrated with onboarding?"
```

## The main ideas

**1. Chunking by speaker.** Transcripts are speaker turns, not paragraphs. A fixed-size
splitter cuts a question off from its answer and mixes the moderator's words into the
participant's. So `chunking.py` has a `speaker_aware` strategy: one chunk per participant
turn, with the moderator's question kept in metadata for context.

**2. Filtering to the participant voice.** A researcher usually wants what the *participant*
said, not the moderator's leading question. The query step (`search.py`, or `llm.py` when an
API key is set) turns the question into `{semantic_query, participant_only, intent}` and the
index filters on speaker role.

**3. Citations.** A quote you can't attribute isn't very useful. Every `SearchHit` carries
`interview · speaker · timestamp`. Speaker-aware chunking is what makes this possible — a
naive window spans several speakers, so it has no single author or timestamp.

**4. Grounded theme synthesis.** `llm.synthesize_themes` hands the model a numbered list of
quotes and tells it to only cite those numbers, then checks the output for citations that
point outside the evidence, to avoid made-up quotes.

## The eval

`data/gold/eval_queries.json` labels relevant turns for each query. `run_eval.py` compares a
naive baseline against the speaker-aware setup:

```
Corpus: 5 interviews · 60 turns · 7 eval queries

config                                | recall@5 |   mrr | precision@5
A  naive chunking (no role filter)    |    0.857 | 0.857 |       0.109
B  speaker-aware + participant filter |    0.929 | 1.000 |       0.543
```

(Exact numbers shift a bit with the model version.)

- Recall goes up (0.86 → 0.93): tight, role-filtered chunks find the relevant turns.
- MRR goes up (0.86 → 1.00): the right turn ranks first.
- Precision is the biggest difference (0.109 → 0.543): of all the text you have to read, far
  more of it is actually relevant. The naive hit buries the quote in a wall of text; the
  speaker-aware hit is the quote.

Embeddings are `bge-small` with an optional cross-encoder reranker.

## Architecture

```
question
  ├─ query understanding   search.py / llm.py   -> {semantic_query, participant_only}
  ├─ speaker-aware chunks   chunking.py          one participant turn per chunk
  ├─ embed                  embedders.py         bge-small (sentence-transformers)
  ├─ filtered search        index.py             cosine + speaker-role filter
  ├─ rerank (optional)      embedders.py         cross-encoder
  ├─ hits with citations    schema.py            interview · speaker · timestamp
  └─ theme synthesis        llm.py               OpenAI, cite-by-number + validation
```

Run the UI: `streamlit run app.py`. Run the tests: `python -m pytest`.

## Notes / what's stubbed

- **Data is synthetic.** Five made-up interviews about a fictional async-standup tool
  ("Cadence"), with themes (onboarding, pricing, integrations, mobile, notifications) planted
  to recur across participants so cross-interview retrieval is testable. Real exports in the
  same JSON shape drop into `data/interviews/` without code changes.
- **The index is in-memory.** Fine for this size; at real scale you'd swap it for a vector DB.
  The build + filtered-search interface stays the same.
- **Embeddings run locally** via sentence-transformers (`bge-small`), downloaded on first run.

— Yash · [github.com/yashkhan42](https://github.com/yashkhan42)
