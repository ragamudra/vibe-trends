"""Stages: evidence features and historical accuracy. Stored beside the ranking; never used in it until weights
are approved (methodology: "No composite formula has been approved").

Rules from the spec (§8, §9): raw values with units, periods and source links; growth = (current - prior) / prior
only when prior > 0; missing is null with a reason, never zero; no historical star counts invented from a snapshot.
"""
import json
import os
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import httpx
import pandas as pd

from . import config, db, llm

_db_lock = threading.Lock()
CUR, PRI = config.CURRENT_PERIOD, config.PRIOR_PERIOD


# ---- HTTP with a resumable cache ---------------------------------------------------------------------
def cached_get(con, url, params=None, headers=None, delay=0.0, method="GET", body=None, secret_params=None):
    """secret_params (API keys) are sent but kept out of the cache key and the stored body."""
    key = method + " " + url + "?" + urllib.parse.urlencode(sorted((params or {}).items())) + json.dumps(body or {})
    with _db_lock:
        row = con.execute("SELECT status, body FROM http_cache WHERE key=?", (key,)).fetchone()
    if row:
        return row["status"], (json.loads(row["body"]) if row["body"] else None)
    time.sleep(delay)
    try:
        r = httpx.request(method, url, params={**(params or {}), **(secret_params or {})} or None, json=body, timeout=40, follow_redirects=True,
                          headers={"user-agent": config.UA_RESEARCH, **(headers or {})})
        status, data = r.status_code, (r.json() if r.status_code == 200 else None)
    except Exception as e:
        return 0, {"error": type(e).__name__}
    if status in (200, 404):  # cache definitive answers only; 403/429/5xx retry next run
        with _db_lock:
            con.execute("INSERT OR REPLACE INTO http_cache VALUES (?,?,?,?)",
                        (key, status, json.dumps(data) if data is not None else None, db.now()))
            con.commit()
    return status, data


def ev(pid, source, metric, value, unit, period, url, query, method, relevance="topic keyword match",
       missing=None, detail=None, geography="Global"):
    return {"prediction_id": pid, "source": source, "metric": metric, "value": value, "unit": unit,
            "period_start": period[0] if period else None, "period_end": period[1] if period else None,
            "geography": geography, "source_url": url, "detail": detail, "query": query, "relevance": relevance,
            "method": method, "missing_reason": None if value is not None else (missing or "not available")}


def growth(cur, pri):
    return None if cur is None or pri is None or pri <= 0 else round((cur - pri) / pri, 4)


def _growth_rows(pid, source, metric, cur, pri, unit, url, q, method):
    g = growth(cur, pri)
    reason = None if g is not None else ("prior period is zero" if pri == 0 else "current or prior value missing")
    return [ev(pid, source, metric + "_current", cur, unit, CUR, url, q, method),
            ev(pid, source, metric + "_prior", pri, unit, PRI, url, q, method),
            ev(pid, source, metric + "_growth", g, "ratio", (PRI[0], CUR[1]), url, q, "(current-prior)/prior", missing=reason)]


# ---- Sources -------------------------------------------------------------------------------------
def openalex(con, pid, q):
    url = "https://api.openalex.org/works"
    method = "OpenAlex full-text search, publication date filter"
    s1, cur = cached_get(con, url, {"search": q, "filter": f"from_publication_date:{CUR[0]},to_publication_date:{CUR[1]}",
                                    "per_page": 50, "sort": "cited_by_count:desc", "select": "id,cited_by_count"})
    s2, pri = cached_get(con, url, {"search": q, "filter": f"from_publication_date:{PRI[0]},to_publication_date:{PRI[1]}",
                                    "per_page": 1, "select": "id"})
    link = "https://openalex.org/works?search=" + urllib.parse.quote(q)
    c = cur["meta"]["count"] if s1 == 200 else None
    p = pri["meta"]["count"] if s2 == 200 else None
    rows = _growth_rows(pid, "openalex", "papers", c, p, "papers", link, q, method)
    cites = sum(w["cited_by_count"] for w in cur["results"]) if s1 == 200 else None
    rows.append(ev(pid, "openalex", "citations_top50_current", cites, "citations", CUR, link, q,
                   "sum of citations of the 50 most-cited matching papers published in the current period",
                   missing=None if s1 == 200 else f"HTTP {s1}"))
    return rows


def github(con, pid, q):
    url = "https://api.github.com/search/repositories"
    h = {"accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        h["authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    delay = 2.1 if "authorization" in h else config.GITHUB_DELAY_S
    method = "GitHub repository search by creation date"
    s1, cur = cached_get(con, url, {"q": f"{q} created:{CUR[0]}..{CUR[1]}", "sort": "stars", "per_page": 10}, h, delay)
    s2, pri = cached_get(con, url, {"q": f"{q} created:{PRI[0]}..{PRI[1]}", "per_page": 1}, h, delay)
    link = "https://github.com/search?type=repositories&q=" + urllib.parse.quote(q)
    c = cur["total_count"] if s1 == 200 else None
    p = pri["total_count"] if s2 == 200 else None
    rows = _growth_rows(pid, "github", "new_repos", c, p, "repositories", link, q, method)
    if s1 == 200:
        items = cur["items"]
        recent = date.fromisoformat(CUR[1]).toordinal() - 90
        active = sum(1 for i in items if date.fromisoformat(i["pushed_at"][:10]).toordinal() >= recent)
        rows.append(ev(pid, "github", "stars_top10_new_repos", sum(i["stargazers_count"] for i in items), "stars",
                       ("snapshot", db.now()[:10]), link, q, "current star snapshot of the 10 most-starred new repos",
                       detail=", ".join(i["full_name"] for i in items)))
        rows.append(ev(pid, "github", "top10_active_last_90d", active, "repositories", ("last 90 days", CUR[1]),
                       link, q, "of the top 10 new repos, how many were pushed in the last 90 days"))
    else:
        for m in ("stars_top10_new_repos", "top10_active_last_90d"):
            rows.append(ev(pid, "github", m, None, "", None, link, q, method, missing=f"HTTP {s1} (rate limit?)"))
    return rows


def hackernews(con, pid, q):
    url = "https://hn.algolia.com/api/v1/search"
    ts = lambda d: int(time.mktime(time.strptime(d, "%Y-%m-%d")))
    method = "Hacker News (Algolia) story search by date"

    def get(per):
        s, d = cached_get(con, url, {"query": q, "tags": "story", "hitsPerPage": 100,
                                     "numericFilters": f"created_at_i>={ts(per[0])},created_at_i<={ts(per[1])}"})
        return (d["nbHits"], sum(h.get("points") or 0 for h in d["hits"])) if s == 200 else (None, None)

    (c, cpts), (p, ppts) = get(CUR), get(PRI)
    link = "https://hn.algolia.com/?query=" + urllib.parse.quote(q)
    rows = _growth_rows(pid, "hackernews", "stories", c, p, "stories", link, q, method)
    rows.append(ev(pid, "hackernews", "points_top100_current", cpts, "points", CUR, link, q,
                   "sum of points of the 100 most relevant stories in the period"))
    return rows


def reddit(con, pid, q):
    url = "https://www.reddit.com/search.json"
    s, d = cached_get(con, url, {"q": q, "t": "year", "limit": 100, "sort": "relevance"}, delay=config.REDDIT_DELAY_S)
    link = "https://www.reddit.com/search/?t=year&q=" + urllib.parse.quote(q)
    method = "Reddit public search, past year (capped at 100 posts)"
    if s != 200:
        miss = f"HTTP {s}: Reddit blocked or rate-limited unauthenticated search"
        return [ev(pid, "reddit", m, None, "", None, link, q, method, missing=miss)
                for m in ("posts_past_year_cap100", "score_past_year")]
    posts = d["data"]["children"]
    per = ("past year", db.now()[:10])
    return [ev(pid, "reddit", "posts_past_year_cap100", len(posts), "posts", per, link, q, method),
            ev(pid, "reddit", "score_past_year", sum(p["data"].get("score", 0) for p in posts), "upvotes", per, link, q, method),
            ev(pid, "reddit", "posts_prior_year", None, "", PRI, link, q, method,
               missing="Reddit search has no custom date range, so growth is unavailable")]


def wikipedia(con, pid, title):
    if not title:
        return [ev(pid, "wikipedia", "pageviews_current", None, "", CUR, None, title, "", missing="no article suggested")]
    art = urllib.parse.quote(title.replace(" ", "_"), safe="")
    url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{art}"
           f"/monthly/20241201/20261130")
    s, d = cached_get(con, url)
    link = "https://en.wikipedia.org/wiki/" + art
    method = "Wikimedia pageviews API, monthly, human users"
    if s != 200:
        return [ev(pid, "wikipedia", "pageviews_current", None, "", CUR, link, title, method,
                   missing=f"HTTP {s}: article not found")]
    by = {i["timestamp"][:6]: i["views"] for i in d["items"]}
    cur = sum(v for k, v in by.items() if k >= "202512")
    pri = sum(v for k, v in by.items() if k < "202512")
    rows = _growth_rows(pid, "wikipedia", "pageviews", cur, pri, "views", link, title, method)
    for r in rows[:2]:
        r["period_start"], r["period_end"] = (("2025-12", "2026-11") if r["metric"].endswith("current") else ("2024-12", "2025-11"))
    return rows


# ---- Applied evidence (Tavily + Haiku) ------------------------------------------------------------
APPLIED_SCHEMA = llm.obj({
    "relevance": {"type": "string", "enum": ["direct", "topic", "none"]},
    "maturity": {"type": "string", "enum": ["research", "prototype", "pilot", "early_deployment", "widespread", "unknown"]},
    "deployments": {"type": "array", "items": llm.obj({"organisation": {"type": "string"}, "description": {"type": "string"},
                                                       "url": {"type": "string"}})},
    "investing_companies": {"type": "array", "items": llm.obj({"name": {"type": "string"}, "url": {"type": "string"}})},
    "funding": {"type": "array", "items": llm.obj({"recipient": {"type": "string"}, "amount": {"type": "number"},
                                                   "currency": {"type": "string"}, "date": {"type": "string"},
                                                   "url": {"type": "string"}})},
    "rationale": {"type": "string"},
})

APPLIED_PROMPT = """Prediction: {outcome}
Topic keywords: {q}

From the search results below, record only evidence that is explicitly stated in them:
- relevance: 'direct' only if results speak to the specific outcome in the prediction; 'topic' if only to the wider
  field (e.g. AI in general); 'none' otherwise
- maturity of the specific technology or capability the prediction is about (research / prototype / pilot /
  early_deployment / widespread / unknown). Judge that capability, not AI in general. If the prediction is about a
  market figure, policy or event rather than a technology, use unknown.
- verified real-world deployments (organisation + what), companies investing in it, and funding rounds with amounts
Every item needs the URL of the result it came from. Do not use outside knowledge. Empty lists are fine.

{results}"""


def applied(con, p):
    q = p["evidence_query"]
    s, d = cached_get(con, "https://api.tavily.com/search", method="POST",
                      headers={"authorization": "Bearer " + os.environ["TAVILY_API_KEY"]},
                      body={"query": f"{q} deployments companies funding 2026", "search_depth": "basic",
                            "max_results": config.APPLIED_MAX_RESULTS, "start_date": "2026-01-01",
                            "end_date": config.THROUGH})
    method = "Tavily search + Claude Haiku reading of the returned results"
    if s != 200 or not d.get("results"):
        return [ev(p["prediction_id"], "applied", "maturity", None, "", None, None, q, method,
                   missing=f"search failed or empty (HTTP {s})")]
    results = "\n\n".join(f"<source url=\"{r['url']}\">\n{r['title']}\n{r.get('content', '')[:2500]}\n</source>"
                          for r in d["results"])
    data, note = llm.call_json(con, "applied", p["prediction_id"],
                               APPLIED_PROMPT.format(outcome=p["canonical_outcome"], q=q, results=results), APPLIED_SCHEMA)
    if not data:
        return [ev(p["prediction_id"], "applied", "maturity", None, "", None, None, q, method, missing=f"LLM {note}")]
    urls = {r["url"] for r in d["results"]}
    keep = lambda items: [i for i in items if i.get("url") in urls]  # drop anything not traceable to a result
    deps, invs, funds = keep(data["deployments"]), keep(data["investing_companies"]), keep(data["funding"])
    pid, per, rel = p["prediction_id"], ("2026-01-01", config.THROUGH), data["relevance"]
    rows = [ev(pid, "applied", "maturity_label", None if data["maturity"] == "unknown" else 1, data["maturity"], per,
               None, q, method, relevance=rel, detail=data["rationale"], missing="maturity unknown from results"),
            ev(pid, "applied", "deployments", len(deps), "count", per, None, q, method, relevance=rel,
               detail=json.dumps(deps)),
            ev(pid, "applied", "investing_companies", len(invs), "count", per, None, q, method, relevance=rel,
               detail=json.dumps(invs)),
            ev(pid, "applied", "funding_rounds", len(funds), "count", per, None, q, method, relevance=rel,
               detail=json.dumps(funds))]
    for f in funds:
        rows.append(ev(pid, "applied", "funding_amount", f["amount"], f["currency"], (f["date"], f["date"]), f["url"], q,
                       method, relevance=rel, detail=f["recipient"]))
    return rows


# ---- Historical accuracy -------------------------------------------------------------------------
HIST_SCHEMA = llm.obj({"records": {"type": "array", "items": llm.obj({
    "forecast": {"type": "string"}, "made_on": {"type": "string"}, "deadline": {"type": "string"},
    "original_url": {"type": "string"}, "outcome": {"type": "string"}, "outcome_url": {"type": "string"},
    "grade": {"type": "string", "enum": ["correct", "partial", "incorrect", "unresolved", "out_of_scope"]},
    "basis": {"type": "string", "enum": ["self_assessment", "third_party_review", "source_reported_outcome",
                                         "publication_proxy"]},
    "rationale": {"type": "string"},
})}})

HIST_PROMPT = """Voice: {name} ({typ})
Study cutoff: {cutoff}

Find PAST forecasts made by this voice whose deadline is on or before the cutoff, and grade them ONLY from
evidence in the search results below (no outside knowledge):
- correct / partial / incorrect when a result states what actually happened; otherwise unresolved.
- out_of_scope for forecasts that are not about AI or not by this voice.
- basis: self_assessment (the voice grading itself), third_party_review, source_reported_outcome (a result reports
  the outcome directly), or publication_proxy (the outlet's record, not this person's). An institution's record is
  never a person's record.
Every record needs the URL it came from. Return an empty list if nothing qualifies.

{results}"""


def history(con):
    for t in ("history", "accuracy"):
        con.execute(f"DELETE FROM {t}")
    voices = con.execute(f"""SELECT e.expert_id, e.name, e.type, count(DISTINCT v.prediction_id) n FROM votes v
                             JOIN experts e USING (expert_id) GROUP BY 1 ORDER BY n DESC, e.name
                             LIMIT {config.HISTORY_MAX_VOICES}""").fetchall()

    def run(v):
        s, d = cached_get(con, "https://api.tavily.com/search", method="POST",
                          headers={"authorization": "Bearer " + os.environ["TAVILY_API_KEY"]},
                          body={"query": f"\"{v['name']}\" past AI predictions how accurate review scorecard",
                                "search_depth": "basic", "max_results": 5, "end_date": config.THROUGH,
                                "include_raw_content": "markdown"})
        if s != 200 or not d.get("results"):
            return v, None
        results = "\n\n".join(f"<source url=\"{r['url']}\">\n{r['title']}\n{(r.get('raw_content') or r.get('content') or '')[:6000]}\n</source>"
                              for r in d["results"])
        data, _ = llm.call_json(con, "history", v["expert_id"],
                                HIST_PROMPT.format(name=v["name"], typ=v["type"], cutoff=config.THROUGH, results=results),
                                HIST_SCHEMA)
        urls = {r["url"] for r in d["results"]}
        return v, [r for r in (data or {}).get("records", []) if r["original_url"] in urls or r["outcome_url"] in urls]

    with ThreadPoolExecutor(config.LLM_WORKERS) as ex:
        outs = list(ex.map(run, voices))
    for v, recs in outs:
        for r in recs or []:
            hid = db.next_id(con, "history", "history_id", "H", 5)
            con.execute("INSERT INTO history VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (hid, v["expert_id"], r["forecast"], r["made_on"], r["deadline"], r["original_url"],
                         r["outcome"], r["outcome_url"], r["grade"], r["basis"], r["rationale"], config.MODEL))
    # Accuracy = (correct + 0.5 partial) / (correct + partial + incorrect), per basis and pooled personal record.
    for v in voices:
        recs = con.execute("SELECT grade, basis FROM history WHERE expert_id=?", (v["expert_id"],)).fetchall()
        groups = {b: [r["grade"] for r in recs if r["basis"] == b] for b in {r["basis"] for r in recs}}
        groups["pooled_excluding_proxies"] = [r["grade"] for r in recs if r["basis"] != "publication_proxy"]
        for basis, grades in groups.items():
            c, pa, i = grades.count("correct"), grades.count("partial"), grades.count("incorrect")
            den = c + pa + i
            con.execute("INSERT INTO accuracy VALUES (?,?,?,?,?,?,?,?)",
                        (v["expert_id"], basis, c, pa, i, grades.count("unresolved"), den,
                         round((c + 0.5 * pa) / den, 4) if den else None))
    con.commit()
    n = con.execute("SELECT count(*) FROM accuracy WHERE basis='pooled_excluding_proxies' AND denominator>0").fetchone()[0]
    print(f"history: {len(voices)} voices checked, {n} with a graded record")


# ---- Orchestration -------------------------------------------------------------------------------
def evidence(con):
    con.execute("DELETE FROM feature_evidence")
    scoped = con.execute("SELECT name FROM sqlite_master WHERE name='evidence_scope'").fetchone()
    preds = con.execute("SELECT * FROM predictions WHERE evidence_query IS NOT NULL"
                        + (" AND prediction_id IN (SELECT prediction_id FROM evidence_scope)" if scoped else "")
                        + " ORDER BY prediction_id").fetchall()
    print(f"  evidence for {len(preds)} predictions", flush=True)
    jobs = {
        "openalex": lambda p: openalex(con, p["prediction_id"], p["evidence_query"]),
        "github": lambda p: github(con, p["prediction_id"], p["evidence_query"]),
        "hackernews": lambda p: hackernews(con, p["prediction_id"], p["evidence_query"]),
        "reddit": lambda p: reddit(con, p["prediction_id"], p["evidence_query"]),
        "wikipedia": lambda p: wikipedia(con, p["prediction_id"], p["wikipedia_article"]),
        "applied": lambda p: applied(con, p),
    }

    def run_source(name):  # each source runs sequentially (own rate limit); sources run in parallel
        out = []
        for p in preds:
            try:
                out += jobs[name](p)
            except llm.BudgetExceeded as e:
                print("STOP:", e)
                break
            except Exception as e:
                out.append(ev(p["prediction_id"], name, "error", None, "", None, None, p["evidence_query"], "",
                              missing=f"{type(e).__name__}: {str(e)[:120]}"))
        print(f"  {name}: {len(out)} evidence rows", flush=True)
        return out

    with ThreadPoolExecutor(len(jobs)) as ex:
        all_rows = [r for rows in ex.map(run_source, jobs) for r in rows]
    for n, r in enumerate(all_rows, 1):
        con.execute("INSERT INTO feature_evidence VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f"F{n:06d}", r["prediction_id"], r["source"], r["metric"], r["value"], r["unit"],
                     r["period_start"], r["period_end"], r["geography"], r["source_url"], r["detail"], db.now(),
                     r["query"], r["relevance"], r["method"], r["missing_reason"]))
    con.commit()


def matrix(con):
    """One row per reviewed prediction: support features + wide pivot of evidence + history coverage."""
    base = pd.read_sql("""
      SELECT p.prediction_id, p.canonical_outcome, COALESCE(p.horizon, 'Unresolved') horizon, p.deadline,
        r.rank AS overall_rank,
        (SELECT count(*) FROM votes v WHERE v.prediction_id=p.prediction_id AND v.stance='support') supporters,
        (SELECT count(*) FROM votes v WHERE v.prediction_id=p.prediction_id AND v.stance='oppose') opponents,
        (SELECT count(*) FROM votes v WHERE v.prediction_id=p.prediction_id AND v.stance NOT IN ('support','oppose')) other_views,
        (SELECT count(*) FROM votes v JOIN experts e USING (expert_id) WHERE v.prediction_id=p.prediction_id
           AND v.stance='support' AND e.type='individual') individual_supporters,
        (SELECT count(*) FROM votes v JOIN experts e USING (expert_id) WHERE v.prediction_id=p.prediction_id
           AND v.stance='support' AND e.type='institution') institution_supporters,
        (SELECT count(*) FROM votes v JOIN experts e USING (expert_id) WHERE v.prediction_id=p.prediction_id
           AND e.geography='India') india_voices,
        (SELECT count(DISTINCT s.article_id) FROM prediction_statements ps JOIN statements s USING (statement_id)
           WHERE ps.prediction_id=p.prediction_id) independent_sources,
        (SELECT count(DISTINCT a.site) FROM prediction_statements ps JOIN statements s USING (statement_id)
           JOIN articles a USING (article_id) WHERE ps.prediction_id=p.prediction_id) distinct_sites,
        c.size raw_cluster_size, c.cohesion
      FROM predictions p LEFT JOIN clusters c USING (cluster_id)
      LEFT JOIN ranks r ON r.entity_type='prediction' AND r.entity_id=p.prediction_id AND r.view='overall'""", con)
    evd = pd.read_sql("SELECT prediction_id, source || '_' || metric AS col, value, unit FROM feature_evidence", con)
    wide = evd.pivot_table(index="prediction_id", columns="col", values="value", aggfunc="first") if len(evd) else None
    mat = evd[evd.col == "applied_maturity_label"][["prediction_id", "unit"]].rename(columns={"unit": "applied_maturity"})
    hist = pd.read_sql("""SELECT v.prediction_id, count(a.expert_id) supporters_with_record,
                            SUM(a.correct + 0.5 * a.partial) * 1.0 / NULLIF(SUM(a.denominator), 0) supporter_pooled_accuracy
                          FROM votes v LEFT JOIN accuracy a ON a.expert_id=v.expert_id
                            AND a.basis='pooled_excluding_proxies' AND a.denominator > 0
                          WHERE v.stance='support' GROUP BY 1""", con)
    auth = pd.read_sql("""SELECT ps.prediction_id, max(sa.authority) source_authority_max,
                            avg(sa.authority) source_authority_mean
                          FROM prediction_statements ps JOIN statements s USING (statement_id)
                          JOIN articles a USING (article_id) JOIN site_authority sa ON sa.site = a.site
                          GROUP BY 1""", con)
    df = (base.merge(hist, on="prediction_id", how="left").merge(mat, on="prediction_id", how="left")
          .merge(auth, on="prediction_id", how="left"))
    if wide is not None:
        wide = wide.drop(columns=[c for c in wide.columns if c in ("applied_maturity_label",) or c.endswith("_error")],
                         errors="ignore")
        df = df.merge(wide.reset_index(), on="prediction_id", how="left")
    feat_cols = [c for c in df.columns if c not in ("prediction_id", "canonical_outcome", "horizon", "deadline")]
    df["feature_coverage"] = df[feat_cols].notna().mean(axis=1).round(3)
    df.to_sql("features", con, if_exists="replace", index=False)
    con.commit()
    print(f"features: {len(df)} predictions x {len(df.columns)} columns; mean coverage {df.feature_coverage.mean():.0%}")

# ---- Source authority (Haiku classifies each site once) ------------------------------------------
AUTH_SCHEMA = llm.obj({"sites": {"type": "array", "items": llm.obj({
    "site": {"type": "string"},
    "category": {"type": "string", "enum": list(config.AUTHORITY)},
    "rationale": {"type": "string"},
})}})

AUTH_PROMPT = """Classify each website by what kind of source it is, using the domain and an example article title.
research_institution = university, research lab, think tank or research group (e.g. Epoch AI, Stanford HAI)
major_publication = established national or international news or business outlet (e.g. Reuters, Economic Times)
industry_analyst = analyst or consulting firm (e.g. Gartner, Forrester, McKinsey)
official_body = government, regulator or multilateral body
company_official = a company's own site or blog
trade_media = specialist tech or industry media
newsletter_or_podcast = Substack, personal newsletter or podcast site
personal_blog = an individual's blog or small personal site
aggregator_or_content_farm = SEO content, AI-generated listicles, aggregators
other = anything else
If unsure between two, choose the lower-standing category.

{rows}"""


def authority(con, batch=60):
    sites = con.execute("""SELECT a.site, min(a.title) title FROM articles a
                           WHERE a.article_id IN (SELECT article_id FROM statements) AND a.site NOT IN
                           (SELECT site FROM site_authority) GROUP BY a.site ORDER BY a.site""").fetchall()
    for i in range(0, len(sites), batch):
        part = sites[i:i + batch]
        rows = "\n".join(f"- {s['site']} | e.g. \"{(s['title'] or '')[:90]}\"" for s in part)
        data, _ = llm.call_json(con, "authority", part[0]["site"], AUTH_PROMPT.format(rows=rows), AUTH_SCHEMA)
        valid = {s["site"] for s in part}
        for it in (data or {}).get("sites", []):
            if it["site"] in valid:
                con.execute("INSERT OR REPLACE INTO site_authority VALUES (?,?,?,?)",
                            (it["site"], it["category"], config.AUTHORITY[it["category"]], it["rationale"]))
        con.commit()
    n = con.execute("SELECT count(*) FROM site_authority").fetchone()[0]
    print(f"authority: {n} sites classified")
