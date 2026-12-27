# Vibe Trends 2027: Part 1 research pipeline

A lean, resumable Python pipeline that collects public AI forecasts published from 1 October to 24 December 2026,
groups them by meaning and ranks them by how many distinct voices support them. It implements the
[methodology](https://docs.google.com/document/d/1fLgcC7idUlrBCPOHIlXxbOKG8wAzQivu16k_y97C64A/edit) and the
[reusable prompt](https://docs.google.com/document/d/14GOPWLMkst0aTefocxXDr3gkrkZI-2OCS4rXbYzgDIg/edit).
It is a deliberately smaller version of the engineering spec, sized to a ₹500 budget.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install anthropic httpx trafilatura sentence-transformers scikit-learn pandas python-dotenv
.venv/bin/python run.py all        # every stage; safe to stop and re-run
.venv/bin/python run.py status     # counts and spend
.venv/bin/python run.py extract --limit 10   # one stage, capped (smoke tests)
```

Keys (`ANTHROPIC_API_KEY`, `TAVILY_API_KEY`, `GITHUB_TOKEN`, `OPENALEX_API_KEY`) are read from this folder's own `.env` (git-ignored). They are never written anywhere else.

## Stages

| Stage | What it does | Cost |
|---|---|---|
| plan | Broad, India and named-expert queries from `vt/config.py` | free |
| search | Tavily, limited to the study window; every hit kept | Tavily free tier |
| fetch | Page text and date with Trafilatura; Tavily's copy if the site blocks | free |
| extract | Claude Haiku 5.5 pulls testable forecasts; exclusions logged with reasons | ~₹0.35 per article |
| cluster | Local sentence embeddings (all-mpnet-base-v2), cosine distance, average-linkage clustering | free |
| review | Haiku splits and merges each candidate group; dissent kept with stance | small |
| tag | Haiku assigns C01–C09; horizon computed from the deadline year | small |
| rank | One vote per voice per prediction; competition ranks overall and by horizon | free |
| coverage | Checks the six audit topics: match, weak or gap. Never boosts rank | free |
| export | CSVs + manifest in `runs/<RUN_ID>/export/` | free |

Every Claude response is cached by its exact input, so re-running a stage costs nothing. A hard stop prevents
new Claude calls once spend reaches `BUDGET_INR` (₹500).

## Deliberate simplifications versus the spec

- No migrations, job leases or full test suite. Repeatability was not a priority for this run.
- No social-media or Google Trends features (paid or unofficial APIs). Paper/GitHub evidence and historical
  accuracy come in a later milestone.
- The cluster threshold (0.30) is a starting value. `cluster` prints a sensitivity table, and the pilot's
  reviewed groups have not yet been used to calibrate it.
