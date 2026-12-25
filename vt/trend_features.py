"""Evidence features and the composite score per trend line.

Momentum, not volume: research (OpenAlex), developer (GitHub), community (Hacker News) and public (Wikipedia) are
scored on growth, this period vs the one before. Keyword search first, then a local meaning filter: each returned
item's title (and repo description) is embedded with the clustering model and kept only if it is close in meaning to
the trend line. The matched share of the fetched items, times the engine's total count, estimates the matching total
in each period. Growth needs at least MIN_ITEMS matches in one of the two periods.
Applied evidence is the directional signal: Tavily results read by Haiku, which judges whether real-world facts move
toward the prediction, against it or neither.
"""
import json
import os
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import config, features, llm

CUR, PRI = config.CURRENT_PERIOD, config.PRIOR_PERIOD
SIM = 0.35          # cosine similarity needed for an item to count as about the trend
MIN_ITEMS = 3
OPENALEX_PAGES, HN_HITS, GITHUB_PER_PAGE = 1, 1000, 100   # 1,000 papers, 1,000 stories, 100 repos per period
GITHUB_TOP = 300
APPLIED_TOP = 400
MIN_BASE = {"research": 20, "developer": 20, "community": 20, "public": 10000}  # last-year count needed for growth   # real-world search (Tavily pay-as-you-go) for the top lines by voices


def _openalex(con, q, per):
    items, total = [], None
    for page in range(1, OPENALEX_PAGES + 1):
        s, d = features.cached_get(con, "https://api.openalex.org/works", {
            "search": q, "filter": f"from_publication_date:{per[0]},to_publication_date:{per[1]}",
            "per_page": 200, "page": page, "select": "id,title,cited_by_count"},
            secret_params={"api_key": os.environ["OPENALEX_API_KEY"]} if os.environ.get("OPENALEX_API_KEY") else None)
        if s != 200:
            break
        total = d["meta"]["count"]
        items += [{"text": w.get("title") or "", "n": w.get("cited_by_count") or 0, "url": w["id"]} for w in d["results"]]
        if len(d["results"]) < 200:
            break
    return total, items


def _hn(con, q, per):
    ts = lambda x: int(time.mktime(time.strptime(x, "%Y-%m-%d")))
    s, d = features.cached_get(con, "https://hn.algolia.com/api/v1/search", {
        "query": q, "tags": "story", "hitsPerPage": HN_HITS, "attributesToRetrieve": "title,points,objectID",
        "numericFilters": f"created_at_i>={ts(per[0])},created_at_i<={ts(per[1])}"})
    if s != 200:
        return None, []
    return d["nbHits"], [{"text": h.get("title") or "", "n": h.get("points") or 0,
                          "url": "https://news.ycombinator.com/item?id=" + h["objectID"]} for h in d["hits"]]


def _github(con, q, per):
    h = {"accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        h["authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    s, d = features.cached_get(con, "https://api.github.com/search/repositories",
                               {"q": f"{q} created:{per[0]}..{per[1]}", "per_page": GITHUB_PER_PAGE},
                               h, 2.1 if "authorization" in h else config.GITHUB_DELAY_S)
    if s != 200:
        return None, []
    return d["total_count"], [{"text": f"{i['name'].replace('-', ' ')}: {i.get('description') or ''} {' '.join(i.get('topics') or [])}",
                               "n": i["stargazers_count"], "url": i["html_url"]} for i in d["items"]]


SOURCES = {"research": _openalex, "community": _hn, "developer": _github}


APPLIED_SCHEMA = llm.obj({**features.APPLIED_SCHEMA["properties"],
                          "direction": {"type": "string", "enum": ["toward", "against", "neither"]}})

APPLIED_PROMPT = """Prediction: {line}
Topic keywords: {q}

From the search results below, record only evidence that is explicitly stated in them:
- direction: do the real-world facts in these results (deployments, spending, results, policy moves) show things
  moving TOWARD this prediction coming true, AGAINST it, or NEITHER (no relevant facts, or mixed)? Forecasts and
  opinions in the results are not facts.
- relevance: 'direct' if results speak to this specific outcome; 'topic' if only the wider field; 'none' otherwise
- maturity of the specific capability the prediction is about (research / prototype / pilot / early_deployment /
  widespread / unknown); unknown for market figures, policy or events
- verified deployments, companies investing, funding rounds with amounts
Every item needs the URL of the result it came from. Do not use outside knowledge. Empty lists are fine.

{results}"""


def _applied(con, t):
    q = t["evidence_query"]
    s, d = features.cached_get(con, "https://api.tavily.com/search", method="POST",
                               headers={"authorization": "Bearer " + os.environ["TAVILY_API_KEY"]},
                               body={"query": f"{q} 2026", "search_depth": "basic",
                                     "max_results": config.APPLIED_MAX_RESULTS, "start_date": "2026-01-01",
                                     "end_date": config.THROUGH})
    if s != 200 or not d.get("results"):
        return None
    results = "\n\n".join(f"<source url=\"{r['url']}\">\n{r['title']}\n{r.get('content', '')[:2500]}\n</source>"
                          for r in d["results"])
    data, _ = llm.call_json(con, "trend_applied", t["trend_id"],
                            APPLIED_PROMPT.format(line=t["prediction"], q=q, results=results), APPLIED_SCHEMA)
    if not data:
        return None
    urls = {r["url"] for r in d["results"]}
    keep = lambda items: [i for i in items if i.get("url") in urls]
    return {"direction": data["direction"], "relevance": data["relevance"], "maturity": data["maturity"],
            "deployments": keep(data["deployments"]), "investing": keep(data["investing_companies"]),
            "funding": keep(data["funding"]), "rationale": data["rationale"], "urls": sorted(urls)}


def evidence(con, ids=None):
    from . import analyze
    t = pd.read_sql("""SELECT t.trend_id, t.prediction, t.evidence_query, t.wikipedia_article FROM trends t
                       JOIN trend_conviction c USING (trend_id)
                       WHERE COALESCE(t.scope, 'in') = 'in' AND c.supporters + c.opponents > 0""", con)
    if ids is not None:
        t = t[t.trend_id.isin(ids)]
    t = t[t.evidence_query.fillna("").str.strip() != ""].reset_index(drop=True)
    queries = sorted(set(t.evidence_query))
    # GitHub allows 30 searches a minute: limit it to the leading lines (by voices, then conviction).
    lead = pd.read_sql("SELECT trend_id, supporters + opponents n, conviction FROM trend_conviction", con)
    lead = t.merge(lead, on="trend_id").sort_values(["n", "conviction"], ascending=False)
    gh_queries = set(lead.evidence_query.head(GITHUB_TOP))
    print(f"  trend evidence: {len(t)} lines, {len(queries)} distinct queries", flush=True)

    import sqlite3
    import threading
    local = threading.local()

    def own():  # one connection per thread: a shared connection deadlocks under many threads
        if not hasattr(local, "con"):
            c = sqlite3.connect(config.DB_PATH, timeout=60, check_same_thread=False)
            c.row_factory = sqlite3.Row
            local.con = c
        return local.con

    def one(name, q):
        fn = SOURCES[name]
        if name == "developer" and q not in gh_queries:
            return q, {"cur": (None, []), "pri": (None, [])}
        c = own()
        cur, pri = fn(c, q, CUR), fn(c, q, PRI)
        short = " ".join(q.split()[:2])
        if not (cur[0] or pri[0]) and short != q:  # nothing found: retry with the first two words
            cur, pri = fn(c, short, CUR), fn(c, short, PRI)
        return q, {"cur": cur, "pri": pri}

    def fetch(name):
        workers = 3 if name == "developer" else 6  # GitHub allows 30 searches a minute
        with ThreadPoolExecutor(workers) as ex:
            out = dict(ex.map(lambda q: one(name, q), queries))
        print(f"  fetched {name}", flush=True)
        return name, out

    def applied_all():
        res = {}
        if os.environ.get("VT_SKIP_APPLIED"):  # free sources only (applied runs in its own process)
            return "applied", res
        # Read back only the lines applied_prefetch covered (the top APPLIED_TOP by voices); never start new paid
        # searches here.
        top = {r[0] for r in con.execute("""SELECT t.trend_id FROM trends t JOIN trend_conviction c USING (trend_id)
                     WHERE COALESCE(t.scope, 'in') = 'in' AND c.supporters + c.opponents > 0 AND COALESCE(t.evidence_query, '') != ''
                     ORDER BY c.supporters + c.opponents DESC, t.trend_id LIMIT ?""", (APPLIED_TOP,))}
        for row in t.to_dict("records"):
            if row["trend_id"] in top:
                res[row["trend_id"]] = _applied(con, row)
        print("  fetched applied", flush=True)
        return "applied", res

    with ThreadPoolExecutor(5) as ex:
        futs = [ex.submit(fetch, n) for n in SOURCES] + [ex.submit(applied_all)]
        got = dict(f.result() for f in futs)
    wiki = {r.trend_id: features.wikipedia(con, r.trend_id, r.wikipedia_article if isinstance(r.wikipedia_article, str) and r.wikipedia_article.strip() else None) for r in t.itertuples()}

    # Meaning filter: embed every distinct item text once, and each trend line.
    texts = sorted({i["text"] for n in SOURCES for q in got[n].values() for side in q.values() for i in side[1] if i["text"]})
    print(f"  embedding {len(texts)} item texts", flush=True)
    E = dict(zip(texts, analyze.embed(texts))) if texts else {}
    L = dict(zip(t.trend_id, analyze.embed(t.prediction.tolist())))

    rows = []
    for r in t.itertuples():
        rec = {"trend_id": r.trend_id}
        for n in SOURCES:
            est, top = {}, []
            for side in ("cur", "pri"):
                total, items = got[n][r.evidence_query][side]
                if total is None:
                    est[side] = None
                    continue
                m = [i for i in items if i["text"] and float(E[i["text"]] @ L[r.trend_id]) >= SIM]
                est[side] = round(total * len(m) / len(items)) if items else 0
                rec[f"{n}_matched_{side}"] = len(m)
                if side == "cur":
                    rec[f"{n}_engagement_cur"] = sum(i["n"] for i in m)
                    top = sorted(m, key=lambda i: -i["n"])[:3]
            rec[f"{n}_est_cur"], rec[f"{n}_est_pri"] = est.get("cur"), est.get("pri")
            enough = max(rec.get(f"{n}_matched_cur", 0), rec.get(f"{n}_matched_pri", 0)) >= MIN_ITEMS
            rec[f"{n}_growth"] = features.growth(est.get("cur"), est.get("pri")) if enough else None
            rec[f"{n}_examples"] = json.dumps([{"title": i["text"][:120], "url": i["url"]} for i in top])
        w = {x["metric"]: x["value"] for x in wiki[r.trend_id]}
        rec["public_views_cur"], rec["public_growth"] = w.get("pageviews_current"), w.get("pageviews_growth")
        a = got["applied"].get(r.trend_id)
        if a:
            rec.update({"applied_direction": a["direction"], "applied_relevance": a["relevance"],
                        "applied_maturity": a["maturity"], "applied_deployments": len(a["deployments"]),
                        "applied_investing": len(a["investing"]), "applied_funding": len(a["funding"]),
                        "applied_note": a["rationale"], "applied_detail": json.dumps(a)})
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_sql("trend_evidence", con, if_exists="replace", index=False)
    con.commit()
    print(f"trend evidence: {len(df)} lines; growth available: "
          + ", ".join(f"{n} {df[f'{n}_growth'].notna().sum()}" for n in SOURCES)
          + f", public {df.public_growth.notna().sum()}, applied {df.get('applied_direction', pd.Series()).notna().sum()}")


DIRECTION = {"toward": 1.0, "neither": 0.5, "against": 0.0}


def score(con):
    """Composite per trend with the approved weights. Each group is a 0-1 percentile (or a 0-1 level), missing = 0.5."""
    t = pd.read_sql("SELECT t.trend_id, c.conviction, c.supporters, c.opponents FROM trends t JOIN trend_conviction c USING (trend_id)", con)
    ev = pd.read_sql("SELECT * FROM trend_evidence", con) if con.execute(
        "SELECT 1 FROM sqlite_master WHERE name='trend_evidence'").fetchone() else pd.DataFrame({"trend_id": []})
    votes = pd.read_sql("""SELECT tv.trend_id, tv.voice, tv.stance, tv.weight, a.article_id, a.site FROM trend_votes tv
                           JOIN statements s USING (statement_id) JOIN articles a USING (article_id)""", con)
    ind = votes.groupby("trend_id").agg(articles=("article_id", "nunique"), sites=("site", "nunique"))
    rec = votes[(votes.stance == "support") & (votes.weight != 1.0)].groupby("trend_id").weight.mean() / 2
    df = t.merge(ev, on="trend_id", how="left").merge(ind, on="trend_id", how="left")
    df["track"] = df.trend_id.map(rec)
    pct = lambda s: (lambda x: (x.rank(method="average") - 1) / max(x.notna().sum() - 1, 1))(pd.to_numeric(s, errors="coerce"))
    ok = df.get("applied_relevance", pd.Series(index=df.index, dtype=object)).isin(["direct", "topic"])
    g = pd.DataFrame({"trend_id": df.trend_id})
    g["support"] = pct(df.supporters.fillna(0) - df.opponents.fillna(0))
    applied_parts = pd.concat([
        df.get("applied_direction", pd.Series(index=df.index, dtype=object)).map(DIRECTION).where(ok),
        df.get("applied_maturity", pd.Series(index=df.index, dtype=object)).map(config.MATURITY_LEVEL).where(ok),
        pct(pd.to_numeric(df.get("applied_deployments"), errors="coerce").where(ok)),
        pct(pd.to_numeric(df.get("applied_funding"), errors="coerce").where(ok))], axis=1)
    # Direction counts double: it is the one applied signal that says whether the prediction is coming true.
    applied_parts.insert(0, "dir2", applied_parts.iloc[:, 0])
    g["applied"] = applied_parts.mean(axis=1, skipna=True)
    g["track"] = df.track
    g["independence"] = pd.concat([pct(df.articles), pct(df.sites)], axis=1).mean(axis=1, skipna=True)
    for n in ("research", "developer", "community", "public"):
        g[n] = pct(df.get(f"{n}_growth"))
    W = {k: w for k, _, w, _, _ in config.SCORE_GROUPS if w}
    neutral = g[list(W)].isna()
    g[list(W)] = g[list(W)].fillna(0.5)
    g["composite"] = (sum(g[k] * w for k, w in W.items()) / sum(W.values()) * 100).round(1)
    g["neutral_groups"] = neutral.apply(lambda r: ", ".join(k for k, v in r.items() if v), axis=1)
    g["conviction"] = df.conviction
    g.round(4).to_sql("trend_scores", con, if_exists="replace", index=False)
    con.commit()
    print(f"trend scores: {len(g)} lines; mean groups filled neutral {neutral.sum(axis=1).mean():.1f} of {len(W)}")


def applied_prefetch(con):
    """Fill the search and Claude caches for the applied signal, one database connection per thread (a shared
    connection deadlocked under many threads). The evidence stage then reads these answers from the cache."""
    import sqlite3
    import threading
    t = pd.read_sql("""SELECT t.trend_id, t.prediction, t.evidence_query FROM trends t JOIN trend_conviction c USING (trend_id)
                       WHERE COALESCE(t.scope, 'in') = 'in' AND c.supporters + c.opponents > 0
                         AND COALESCE(t.evidence_query, '') != ''
                       ORDER BY c.supporters + c.opponents DESC, t.trend_id LIMIT ?""", con, params=(APPLIED_TOP,)).to_dict("records")
    local = threading.local()

    def own():
        if not hasattr(local, "con"):
            c = sqlite3.connect(config.DB_PATH, timeout=60, check_same_thread=False)
            c.row_factory = sqlite3.Row
            local.con = c
        return local.con

    done = [0]

    def job(row):
        try:
            _applied(own(), row)
        except llm.BudgetExceeded:
            raise
        except Exception as e:
            print(f"  {row['trend_id']}: {type(e).__name__}: {str(e)[:100]}", flush=True)
        done[0] += 1
        if done[0] % 100 == 0:
            print(f"  applied {done[0]}/{len(t)}", flush=True)

    with ThreadPoolExecutor(config.LLM_WORKERS) as ex:
        for f in [ex.submit(job, r) for r in t]:
            try:
                f.result()
            except llm.BudgetExceeded as e:
                print("STOP:", e, flush=True)
                break
    print(f"applied_prefetch: {done[0]} lines", flush=True)


def score_clusters(con):
    """All 17 features per prediction line, combined per cluster (agreed with the user, 2026-12-25), then the weights.
    Combining avoids counting the same thing twice when a cluster has several lines:
      voices for / against   distinct voices across the cluster, each once, stance from their most-viewed line
      articles, sites        distinct across the cluster
      track record           mean past accuracy of the distinct backing voices that have a record
      papers, GitHub, HN, Wikipedia   average over the cluster's lines with data (growth = this year / last year - 1)
      deployments, funding   distinct source links across the cluster
      direction, maturity    average over lines with relevant results
    Each group is a 0-1 percentile across clusters (direction and maturity are already 0-1); missing counts 0.5."""
    lines = pd.read_sql("""SELECT t.trend_id, t.cluster_id, t.prediction, t.statements, c.supporters, c.opponents
                           FROM trends t JOIN trend_conviction c USING (trend_id)
                           WHERE t.scope = 'in' AND c.supporters + c.opponents > 0""", con)
    ev = pd.read_sql("SELECT * FROM trend_evidence", con) if con.execute(
        "SELECT 1 FROM sqlite_master WHERE name='trend_evidence'").fetchone() else pd.DataFrame({"trend_id": []})
    lines = lines.merge(ev, on="trend_id", how="left")
    for col in ("applied_relevance", "applied_direction", "applied_maturity", "applied_detail", "public_views_cur",
                "public_growth") + tuple(f"{n}_{k}" for n in ("research", "developer", "community") for k in ("growth", "est_cur", "est_pri")):
        if col not in lines:
            lines[col] = None

    # Voices, articles, sites: distinct across the cluster.
    v = pd.read_sql("""SELECT tv.trend_id, tv.voice, tv.stance, s.article_id, a.site FROM trend_votes tv
                       JOIN statements s USING (statement_id) JOIN articles a USING (article_id)""", con)
    v = v.merge(lines[["trend_id", "cluster_id", "statements"]], on="trend_id")
    one = v.sort_values("statements", ascending=False).drop_duplicates(["cluster_id", "voice"])
    acc = pd.read_sql("""SELECT expert_id voice, (correct + 0.5 * partial) * 1.0 / denominator acc FROM accuracy
                         WHERE basis = 'pooled_excluding_proxies' AND denominator > 0""", con)
    one = one.merge(acc, on="voice", how="left")
    vg = one.groupby("cluster_id")
    voices_for = vg.apply(lambda g: int((g.stance == "support").sum()), include_groups=False)
    voices_against = vg.apply(lambda g: int((g.stance == "oppose").sum()), include_groups=False)
    track = one[one.stance == "support"].groupby("cluster_id").acc.mean()
    articles, sites = v.groupby("cluster_id").article_id.nunique(), v.groupby("cluster_id").site.nunique()

    # Real world: direction and maturity averaged; deployments and funding as distinct links.
    ok = lines.applied_relevance.isin(["direct", "topic"])
    lines["dir"] = lines.applied_direction.map(DIRECTION).where(ok)
    lines["mat"] = lines.applied_maturity.map(config.MATURITY_LEVEL).where(ok)

    def links(g, key):
        urls = set()
        for d in g.applied_detail[g.applied_relevance.isin(["direct", "topic"])].dropna():
            urls |= {x["url"] for x in json.loads(d).get(key, []) if x.get("url")}
        return len(urls) if g.applied_relevance.isin(["direct", "topic"]).any() else None

    # Topic signals: average over lines with data. Wikipedia: last year = this year / (1 + growth).
    lines["public_est_cur"] = pd.to_numeric(lines.public_views_cur, errors="coerce")
    lines["public_est_pri"] = lines.public_est_cur / (1 + pd.to_numeric(lines.public_growth, errors="coerce"))
    head = lines.assign(n=lines.supporters + lines.opponents).sort_values(["statements", "n", "trend_id"], ascending=[False, False, True]) \
        .groupby("cluster_id").head(1).set_index("cluster_id")
    g = lines.groupby("cluster_id")
    cl = pd.DataFrame({"headline": head.trend_id, "prediction": head.prediction, "lines": g.size()})
    cl["voices_for"], cl["voices_against"] = voices_for, voices_against
    cl["voices_for"] = cl.voices_for.fillna(0).astype(int)
    cl["voices_against"] = cl.voices_against.fillna(0).astype(int)
    cl["track"], cl["articles"], cl["sites"] = track, articles, sites
    cl["direction"], cl["maturity"] = g["dir"].mean(), g["mat"].mean()
    cl["deployments"] = g.apply(lambda x: links(x, "deployments"), include_groups=False)
    cl["funding"] = g.apply(lambda x: links(x, "funding"), include_groups=False)
    for n in ("research", "developer", "community", "public"):
        gr = pd.to_numeric(lines[f"{n}_growth"], errors="coerce")
        pri_all = pd.to_numeric(lines[f"{n}_est_pri"], errors="coerce")
        gr = gr.where(pri_all >= MIN_BASE[n])  # growth from a tiny base (3 repos -> 180) is noise, not momentum
        lines[f"{n}_new"] = (pd.to_numeric(lines[f"{n}_est_cur"], errors="coerce") > 0) & ~(pri_all >= MIN_BASE[n])
        keep = gr.notna()
        lines[f"{n}_g"] = gr
        lines[f"{n}_c"] = pd.to_numeric(lines[f"{n}_est_cur"], errors="coerce").where(keep)
        lines[f"{n}_p"] = pd.to_numeric(lines[f"{n}_est_pri"], errors="coerce").where(keep)
        g = lines.groupby("cluster_id")
        cl[f"{n}_this_year"], cl[f"{n}_last_year"] = g[f"{n}_c"].mean(), g[f"{n}_p"].mean()
        cl[f"{n}_growth"] = g[f"{n}_g"].mean()
        cl[f"{n}_new_topic"] = g[f"{n}_new"].any() & cl[f"{n}_growth"].isna()

    pct = lambda s: (lambda x: (x.rank(method="average") - 1) / max(x.notna().sum() - 1, 1))(pd.to_numeric(s, errors="coerce"))
    grp = pd.DataFrame(index=cl.index)
    grp["support"] = pct(cl.voices_for - cl.voices_against)
    grp["applied"] = pd.concat([cl.direction, cl.direction, cl.maturity, pct(cl.deployments), pct(cl.funding)], axis=1).mean(axis=1, skipna=True)
    grp["track"] = pct(cl.track)
    grp["independence"] = pd.concat([pct(cl.articles), pct(cl.sites)], axis=1).mean(axis=1, skipna=True)
    for n in ("research", "developer", "community", "public"):
        grp[n] = pct(cl[f"{n}_growth"])
    W = {k: w for k, _, w, _, _ in config.SCORE_GROUPS if w}
    neutral = grp[list(W)].isna()
    grp = grp[list(W)].fillna(0.5)
    cl["score"] = (sum(grp[k] * w for k, w in W.items()) / sum(W.values()) * 100).round(1)
    for k in W:
        cl[f"g_{k}"] = grp[k].round(4)
    cl["signals_missing"] = neutral.apply(lambda r: ", ".join(k for k, x in r.items() if x), axis=1)
    lens = dict(con.execute("SELECT trend_id, lens FROM trend_lens").fetchall()) if con.execute(
        "SELECT 1 FROM sqlite_master WHERE name='trend_lens'").fetchone() else {}
    cl["lens"] = cl.headline.map(lens)
    cl = cl.sort_values("score", ascending=False)
    cl.reset_index().to_sql("cluster_scores", con, if_exists="replace", index=False)
    con.commit()
    print(f"cluster scores: {len(cl)} clusters; lens {cl.lens.value_counts().to_dict()}; "
          f"mean groups neutral {neutral.sum(axis=1).mean():.1f} of {len(W)}")
