# Vibe Trends 2027: how the trend of trends is built

Every December, researchers, founders, analysts and labs publish AI predictions for the coming year. Vibe Trends
does not add another list. It collects everyone else's predictions, groups what they say into trends, and ranks the
trends by how strongly the signals line up. This note describes the December 2026 run (`VT2027_20261225_V3`).

The flow has five steps:

1. **Collect** articles from keyword searches and from searches for named voices.
2. **Read** every article and keep the in-scope views on where AI is heading.
3. **Cluster** the views into trends. *(People review the clusters here.)*
4. **Score** every trend on one flat set of 17 features, with fixed weights.
5. **Extract** the top trends for the page.

## The funnel

| Step | Count |
|---|---|
| Web searches | 179 |
| Articles found | 1,915 |
| Articles read (content farms, duplicates and out-of-window pages skipped) | 1,392 |
| In-scope views on where AI is heading | 5,477 |
| Distinct voices (people and organisations) | 962 |
| Trends (clusters of similar views) | 1,248 |
| Technology trends | 481 |

## 1. Collect

Three sets of searches, all limited to pages published 1 October to 24 December 2026 (Tavily search engine):

- **Broad:** 40 queries for year-end AI predictions ("AI predictions 2027", "AI trends next year", India variants).
- **Named voices:** one query per voice for 25 Indian and 40 global experts plus 15 institutions
  ("*name* AI predictions 2027 2028").
- **Technology shifts:** 30 queries phrased as prediction questions ("how AI models will change in 2027", "what
  comes after large language models", "world models / small models / on-device / reasoning / voice / video
  predictions") and 30 queries for technical voices (researchers, lab leaders and engineers who write about
  models and methods).

Links are normalised and duplicate pages dropped by content hash. Each page's text is fetched directly, with the
search engine's copy as a fallback.

## 2. Read

An AI model (Claude Haiku) reads each article and records every view on where AI technology is heading: speaker,
paraphrase, a verbatim quote of up to 40 words, the year given, the stance (for or against) and any stated
probability.

**Kept**
- Forecasts: a voice says a specific outcome will (or will not) happen.
- Trend claims: a voice says something *will* become the norm, the default, the main approach or the hot area, or
  that the field will shift from A to B. It needs a time anchor: a year, "next year", "in the coming years", or a
  year-ahead predictions piece.
- Long horizons ("after 2030", "takes years") and unnamed sources ("experts say"), kept at half weight.

**Left out**
- Vague possibilities ("could", "might" with no expectation)
- A company's own product plans or targets
- Advice ("you should watch X")
- Descriptions of the present, and claims too generic to watch for ("AI transforms industries")
- Out of scope: stock markets, market size and TAM figures, chip and memory market shares, data-centre build-out
  and power, GDP

**Not read:** content-farm sites (SEO and AI-generated aggregators). A site's type is classified once from its
domain and an example title.

**Voices.** The same person or organisation appears under many names. Aliases are grouped by Haiku and by simple
rules (equal names after normalising, "Matt" and "Matthew" with the same surname, a configured alias list). An
analyst speaking for their firm counts as the firm.

## 3. Cluster

**Grouping by meaning.**
- Each view's outcome text becomes a vector (sentence-embedding model all-MiniLM-L6-v2).
- Agglomerative (hierarchical) clustering with cosine distance and average linkage builds a tree of all views.
- The tree is cut at distance 0.45. Any group above 40 views is cut again at 0.35, because very large groups chain
  unrelated claims ("AI market reaches X" next to "AI bubble bursts").
- Views from the technology-shift searches were added afterwards. Each joined the nearest existing cluster when
  its centre was within the same 0.45 distance; the rest formed new clusters by the same rule.

**One line per cluster.** Haiku reads every view in a cluster and:
1. Splits the cluster only if it holds clearly different outcomes. Different years for the same outcome are not
   different outcomes.
2. Writes one plain prediction line with one year: **the earliest year most voices would agree with.** "By 2027"
   also supports "by 2029". If most voices say 2027, the line says 2027; if they spread over 2027–2029, it says
   2029. It also writes one sentence on why that year.
3. Judges every view against that line: supports, opposes, or says nothing about it.
4. Tags scope (in or out), categories (9) and 2–4 plain search keywords.

**Cleaning the clusters.** Four passes:
- Lines that sit in a cluster but are about something else (a different subject, capability or shift) are
  detached and stand as their own trends. Haiku judges this, because embedding similarity alone cannot tell
  "AI automates AI research" apart from "India meets its national AI goals".
- Lines that predict the opposite of their trend's headline ("China becomes the leader" inside "the US keeps
  its lead over China") move out into their own trend, so their voices back the opposite prediction instead of
  counting as support for the headline. Haiku judges this.
- Lines with the same year and near-identical meaning are merged.
- Whole clusters whose headlines make the same general prediction are merged, whatever their years ("AI speeds up
  its own research by 2027" and "AI fully automates AI research by 2028").

For the merges, candidates come from embedding distance and Haiku confirms each one.

**Lens.** Each line is tagged with one lens: *technology* (how AI itself changes: models, how they are built and
run, what AI can do), *enterprise* (how organisations adopt and manage AI) or *society* (economy, jobs, funding,
regulation). A trend takes the lens of its headline line. The page leads with technology.

**Checkpoint.** People reviewed samples of passed and failed views and the cluster list (headline, other lines,
size) before any scoring.

## 4. Score

Every trend is scored on one flat set of 17 features. Each feature is computed for every prediction line, then
combined across the lines in the trend in a way that never counts the same thing twice:

| # | Feature | What it is | Source | Per trend |
|---|---|---|---|---|
| 1 | Voices for | People or organisations who expect it | Our views | Distinct voices, each counted once |
| 2 | Voices against | Voices who expect it not to happen | Our views | Distinct voices |
| 3 | Track record | How often the backing voices' past forecasts came true: (hits + ½ partial) ÷ graded | Published scorecards, graded by Haiku | Average of distinct backing voices with a record |
| 4 | Articles | Articles the views came from | Our articles | Distinct |
| 5 | Sites | Websites the views came from | Our articles | Distinct |
| 6–7 | Papers this year, last year | Research papers on the topic | OpenAlex | Average over lines |
| 8–9 | New repos this year, last year | New GitHub projects on the topic | GitHub | Average over lines |
| 10–11 | Stories this year, last year | Hacker News posts on the topic | Hacker News | Average over lines |
| 12–13 | Views this year, last year | Page views of the closest Wikipedia article | Wikimedia | Average over lines |
| 14 | Real-world direction | Are deployments, spending, results or policy moving **toward** it (1), **against** it (0) or **neither** (0.5)? | Web search + Haiku | Average |
| 15 | Maturity | Research 0, prototype 0.25, pilot 0.5, early deployment 0.75, widespread 1 | Web search + Haiku | Average |
| 16 | Deployments | Named real-world deployments | Web search + Haiku | Distinct source links |
| 17 | Funding rounds | Named funding rounds | Web search + Haiku | Distinct source links |

**Notes on the features**

- **Topic signals (6–13): momentum, not volume.** Growth is this year ÷ last year − 1, so a topic picking up
  beats a topic that has always been big.
- **How topic signals are counted.** The line's keywords are searched in each engine for each year. Each
  returned title is compared by meaning with the prediction (cosine similarity ≥ 0.35), and only matches count.
  The matched share of fetched items, times the engine's total, estimates the count. Fetch sizes: up to 200
  papers, 1,000 stories and 100 repositories per year.
- **Growth needs a real base.** Growth counts only when last year already had at least 20 papers, repositories or
  stories, or 10,000 Wikipedia views, and at least 3 matched items. A topic going from 3 repositories to 180 is
  marked as a *new topic*, not as +5,900% growth, and that feature counts as neutral.
- **Real world (14–17).** One web search per prediction (its keywords plus "2026", top 5 pages from 2026). Haiku
  records only what the pages state, each item with its link. Opinions and forecasts in the pages do not count as
  facts.
- **Coverage, and a known bias.** Two features were collected only for part of the predictions, to limit cost and
  time:
  - real-world search (14–17) for the 400 predictions with the most voices
  - GitHub (8–9) for the 300 with the most voices

  That selection was made before scoring, using voice counts (features 1–2). Everywhere else a missing feature
  counts as neutral. So a prediction with few voices but strong real-world or developer momentum cannot show it,
  and the ranking leans toward predictions that are already widely voiced. All other features (voices, track
  record, sources, papers, Hacker News, Wikipedia) cover every prediction. The planned fix is one real-world and
  one GitHub search per trend, for every trend.

**Weights.** Features are grouped. Each group is scaled to 0–1 across trends (a percentile, or the 0–1 level for
direction and maturity), and a missing group counts 0.5:

| Group | Features | Weight |
|---|---|---|
| Voices that back it | 1 minus 2 | 35% |
| Real-world movement | 14 (counted twice), 15, 16, 17 | 15% |
| Forecasters' track record | 3 | 10% |
| Independent sources | 4 and 5, equal halves | 10% |
| Research growth | 6 ÷ 7 | 10% |
| Developer growth | 8 ÷ 9 | 10% |
| Tech community growth | 10 ÷ 11 | 5% |
| Public interest growth | 12 ÷ 13 | 5% |

The trend score is the weighted sum on a 0–100 scale. Unnamed voices and views beyond 2030 count half when votes
are tallied.

## 5. Extract

- **Ordering:** trends are ranked by score within each horizon: 2027, 2028–2030, after 2030, and no date.
- **Page rules:** a trend appears on the page only if its deadline is 2027 or later and at least one named voice
  backs or opposes it. Everything else stays in the dataset.
- **Page:** shows the top technology trends per horizon and per category, then a short business and society
  section.
- **Labels:** each trend is Strong, Moderate or Early signal (top 15%, next 35%, the rest), or Contested when at
  least 30% of its voices say no.
- **Detail:** opening a trend shows its voices (each listed once) with links, its related predictions, why that
  year, and the evidence in plain words ("up 2.5×", "more than 10× last year's level", "new topic").

## Limits

- Coverage is what the searches found in one quarter, mostly in English. X, LinkedIn and YouTube pages often could
  not be read in full.
- Voices repeat each other; a widely quoted source can look like several.
- Model judgements are made by a model following stated rules: the year chosen, the yes/no stance, the merges and
  the lens.
- Real-world evidence and GitHub activity cover only the most-voiced predictions (see Coverage), which favours
  popular predictions in this edition.
- News searches tend to surface supportive coverage, so real-world direction leans towards "moving toward it".
- Research coverage is thin: the meaning filter on paper titles is strict.
- The score ranks agreement and momentum. It is not a probability.

## Cost and tools

About ₹696 of Claude Haiku calls, plus Tavily search, OpenAlex, GitHub, Hacker News and Wikimedia APIs.
Python, SQLite, sentence-transformers and scikit-learn. Code: https://github.com/ragamudra/vibe-trends
