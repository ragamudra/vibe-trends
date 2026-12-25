"""Trend level: the predictions grouped one level up, each with one testable line, one year and re-scored stances.

trend_cluster  cut the same agglomerative tree (cosine, average linkage) at 0.45 over the 2,695 prediction texts
trend_canon    Haiku reads every statement in a cluster, splits a cluster that mixes different outcomes, writes one
               plain prediction with one year (the earliest year most voices would agree with: "by 2027" also
               supports "by 2029") and judges each statement against that line: supports / opposes / no view
trend_conviction  the expert-conviction score per trend, same rules as before (one latest view per voice,
               content farms excluded, firm 90 / hedged 75 / against 25 or 10, track-record weight)
"""
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import config, conviction, db, llm

CUT = 0.45

CANON_SCHEMA = llm.obj({"groups": {"type": "array", "items": llm.obj({
    "prediction": {"type": "string", "description": "One plain, testable line about what will happen, with the year, e.g. 'AGI is achieved by 2029'"},
    "year": {"type": "string", "description": "YYYY, or empty if no voice gives any timing"},
    "year_reason": {"type": "string", "description": "One sentence: why this year"},
    "categories": {"type": "array", "items": {"type": "string", "enum": list(config.TAXONOMY)}},
    "type": {"type": "string", "enum": ["trend", "milestone", "metric"]},
    "scope": {"type": "string", "enum": ["in", "out"], "description": "in = AI technology, capability, deployment, compute shortage, AI bubble/funding, regulation, jobs; out = stock markets, market size/TAM, chip market share, data-centre build-out and power, GDP"},
    "evidence_query": {"type": "string", "description": "2-4 plain topic words for searching papers, code and news, e.g. 'small language models enterprise'. No names, firms, years, numbers or percentages"},
    "wikipedia_article": {"type": "string", "description": "Closest English Wikipedia article title, or empty"},
    "votes": {"type": "array", "items": llm.obj({
        "statement_id": {"type": "string"},
        "stance": {"type": "string", "enum": ["supports", "opposes", "no_view"]},
        "firmness": {"type": "string", "enum": ["declarative", "qualified", "conditional"]},
        "reason": {"type": "string", "description": "At most 12 words"},
    })},
})}})

CANON_PROMPT = """Below are forecast statements that a clustering step grouped together. Turn them into the prediction(s)
they make, for a public article on where AI is heading.

1. Group the statements by the outcome they forecast. Usually that is one group. Split only when statements forecast
   clearly different outcomes (e.g. "AI cost falls" vs "AI chips run short"). Different years for the same outcome
   are NOT different outcomes. Every statement ID must appear in exactly one group.
2. For each group write ONE plain, testable line about what will happen, with one year. The year is the earliest
   year that most voices would agree with: "by 2027" also supports "by 2028" and "by 2029". If most voices say 2027,
   use 2027. If voices spread across 2027, 2028 and 2029, use 2029. Ignore years after 2030 when choosing, unless
   every voice is after 2030. Leave the year empty only if no voice gives any timing; then write the line without one.
   The line states the outcome only: no forecaster, firm or source names, and no "expects" or "predicts".
3. Judge every statement against YOUR line, not against its own wording:
   supports = it expects the outcome by your year (an earlier year counts); opposes = it expects the outcome not to
   happen, or only well after your year; no_view = it does not say either way about your year (e.g. "not by 2027"
   when your line says 2029).
   firmness: declarative = stated as what will happen; qualified = hedged, a range or "likely"; conditional =
   depends on a stated assumption.
4. categories: 1-3 of {cats}. type: trend (an ongoing shift), milestone (a one-off event), metric (a number reached).
5. scope: out for stock markets, market size / TAM / revenue figures, chip or memory market shares, data-centre
   construction and power, GDP; in for everything about AI technology, capability, deployment, compute shortage,
   the AI bubble and funding, regulation and jobs.
6. evidence_query: 2-4 plain topic words (e.g. "AI agent security", "small language models"), never names, years
   or numbers.

Statements (ID | voice | year they gave | their stance | stated probability | what they said):
{rows}"""


RECUT, BIG_CLUSTER = 0.35, 40   # clusters with more statements than this are re-cut tighter (they chain)


def _agglo(X, cut):
    from sklearn.cluster import AgglomerativeClustering
    if len(X) < 2:
        return np.zeros(len(X), dtype=int)
    return AgglomerativeClustering(n_clusters=None, distance_threshold=cut, metric="cosine",
                                   linkage="average").fit_predict(X)


def trend_cluster(con):
    """Statement level (V3): cut the tree at 0.45; any cluster above BIG_CLUSTER statements is re-cut at 0.35."""
    from . import analyze
    s = pd.read_sql("SELECT statement_id, outcome FROM statements ORDER BY statement_id", con)
    X = analyze.embed(s.outcome.tolist())
    lab = _agglo(X, CUT).astype(object)
    s["c"] = [f"{l}" for l in lab]
    for c, idx in s.groupby("c").groups.items():
        if len(idx) > BIG_CLUSTER:
            sub = _agglo(X[list(idx)], RECUT)
            s.loc[idx, "c"] = [f"{c}.{x}" for x in sub]
    order = s.c.value_counts().index
    s["cluster_id"] = s.c.map({c: f"K{i + 1:04d}" for i, c in enumerate(order)})
    s[["cluster_id", "statement_id"]].to_sql("trend_clusters", con, if_exists="replace", index=False)
    con.commit()
    sizes = s.cluster_id.value_counts()
    print(f"trend_cluster: {len(sizes)} clusters (cut {CUT}, big ones re-cut at {RECUT}); largest {sizes.iloc[0]}, "
          f"single statements {(sizes == 1).sum()}")


def _statements(con, cid):
    return con.execute("""
        SELECT s.statement_id, COALESCE(v.name, e.name) voice, s.deadline, s.deadline_basis, s.scope kind, s.stance, s.stated_probability,
               COALESCE(NULLIF(s.paraphrase, ''), s.excerpt) said, s.conditions
        FROM trend_clusters tc JOIN statements s USING (statement_id) JOIN experts e ON e.expert_id = s.expert_id
        LEFT JOIN experts v ON v.expert_id = s.voice_id
        WHERE tc.cluster_id = ? ORDER BY s.statement_id""", (cid,)).fetchall()


def sample_ids(con, n=20):
    sizes = pd.read_sql("SELECT cluster_id, count(*) n FROM trend_clusters GROUP BY 1 ORDER BY n DESC, cluster_id", con)
    big, mid, small = sizes[sizes.n >= 10], sizes[(sizes.n >= 3) & (sizes.n < 10)], sizes[sizes.n < 3]
    pick = list(big.cluster_id[:8]) + list(mid.cluster_id[::max(len(mid) // 6, 1)][:6]) + list(small.cluster_id[::max(len(small) // 6, 1)][:6])
    return pick[:n]


def trend_canon(con, ids=None):
    con.execute("""CREATE TABLE IF NOT EXISTS trends (trend_id TEXT PRIMARY KEY, cluster_id TEXT, prediction TEXT,
                   year TEXT, horizon TEXT, year_reason TEXT, categories TEXT, type TEXT, evidence_query TEXT,
                   wikipedia_article TEXT, statements INTEGER, scope TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS trend_votes_raw (trend_id TEXT, statement_id TEXT, stance TEXT,
                   firmness TEXT, reason TEXT, PRIMARY KEY (trend_id, statement_id))""")
    ids = ids or [r[0] for r in con.execute("SELECT DISTINCT cluster_id FROM trend_clusters ORDER BY cluster_id")]
    done = {r[0] for r in con.execute("SELECT DISTINCT cluster_id FROM trends")}
    todo = [c for c in ids if c not in done]

    def run(cid):
        st = _statements(con, cid)
        rows = "\n".join(f"{s['statement_id']} | {s['voice']} | {s['deadline'] or '-'} | {s['stance']} | "
                         f"{s['stated_probability'] or '-'} | {(s['said'] or '')[:300]}"
                         + (f" [if: {s['conditions'][:120]}]" if s["conditions"] else "") for s in st)
        prompt = CANON_PROMPT.format(cats=", ".join(f"{k} {v}" for k, v in config.TAXONOMY.items()), rows=rows)
        if len(st) <= BIG:
            data, note = llm.call_json(con, "trend_canon", cid, prompt, CANON_SCHEMA, max_tokens=32000, timeout=600)
        else:
            data, note = _two_pass(con, cid, st, rows)
        return cid, st, data, note

    failed = 0
    with ThreadPoolExecutor(config.LLM_WORKERS) as ex:
        futs = [ex.submit(run, c) for c in todo]
        for f in as_completed(futs):
            try:
                cid, st, data, note = f.result()
            except llm.BudgetExceeded as e:
                print("STOP:", e, flush=True)
                for g in futs:
                    g.cancel()
                break
            except Exception as e:  # one failed call must not stop the others from being saved
                failed += 1
                print(f"  call failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
                continue
            if not data:
                failed += 1
                print(f"  {cid}: no result ({note})", flush=True)
                continue
            try:
                _store(con, cid, st, data)
                con.commit()
            except Exception as e:
                failed += 1
                print(f"  {cid}: store failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
    print(f"trend_canon: {len(todo) - failed} clusters done, {failed} failed; "
          f"{con.execute('SELECT count(*) FROM trends').fetchone()[0]} trends in total")


BIG = 60  # clusters with more statements: write the lines first, then judge statements in batches

LINES_SCHEMA = llm.obj({"groups": {"type": "array", "items": llm.obj(
    {k: v for k, v in CANON_SCHEMA["properties"]["groups"]["items"]["properties"].items() if k != "votes"})}})

VOTE_SCHEMA = llm.obj({"votes": {"type": "array", "items": llm.obj({
    "statement_id": {"type": "string"},
    "line": {"type": "integer", "description": "Number of the prediction line this statement belongs to"},
    "stance": {"type": "string", "enum": ["supports", "opposes", "no_view"]},
    "firmness": {"type": "string", "enum": ["declarative", "qualified", "conditional"]},
    "reason": {"type": "string", "description": "At most 12 words"},
})}})

VOTE_PROMPT = """Prediction lines (already decided):
{lines}

For each statement below: pick the line it belongs to (the outcome it forecasts), then judge it against THAT line:
supports = expects the outcome by the line's year (an earlier year counts); opposes = expects it not to happen, or
only well after that year; no_view = does not say either way about that year.
firmness: declarative = stated as what will happen; qualified = hedged, a range or "likely"; conditional = depends
on a stated assumption.

Statements (ID | voice | year they gave | their stance | stated probability | what they said):
{rows}"""


def _two_pass(con, cid, st, rows):
    prompt = (CANON_PROMPT.split("3. Judge every statement")[0]
              + "3. List the groups only (no statement IDs); the statements are assigned in a later step.\n"
              + "4. categories" + CANON_PROMPT.split("4. categories")[1])
    prompt = prompt.format(cats=", ".join(f"{k} {v}" for k, v in config.TAXONOMY.items()), rows=rows)
    lines, note = llm.call_json(con, "trend_canon", cid, prompt, LINES_SCHEMA, max_tokens=32000, timeout=600)
    if not lines or not lines["groups"]:
        return None, note
    groups = [dict(g, votes=[]) for g in lines["groups"]]
    menu = "\n".join(f"{i + 1}. {g['prediction']}" for i, g in enumerate(groups))
    row_list = rows.split("\n")
    for i in range(0, len(row_list), 50):
        data, note = llm.call_json(con, "trend_votes", f"{cid}:{i}", VOTE_PROMPT.format(lines=menu, rows="\n".join(row_list[i:i + 50])),
                                   VOTE_SCHEMA, max_tokens=16000, timeout=600)
        for v in (data or {}).get("votes", []):
            if 1 <= v["line"] <= len(groups):
                groups[v["line"] - 1]["votes"].append({k: v[k] for k in ("statement_id", "stance", "firmness", "reason")})
    return {"groups": groups}, "two-pass"


def _horizon(year):
    if not year or not year.isdigit():
        return "No deadline"
    y = int(year)
    return "Short term" if y <= 2027 else "Long term" if y <= 2030 else "After 2030"


def _store(con, cid, st, data):
    valid = {s["statement_id"] for s in st}
    seen = set()
    groups = [g for g in data["groups"] if any(v["statement_id"] in valid for v in g["votes"])]
    for i, g in enumerate(groups):
        tid = cid.replace("K", "T") + ("" if len(groups) == 1 else f"-{i + 1:02d}")
        votes = [v for v in g["votes"] if v["statement_id"] in valid and v["statement_id"] not in seen]
        seen |= {v["statement_id"] for v in votes}
        year = re.sub(r"\D", "", g["year"])[:4]
        con.execute("INSERT OR REPLACE INTO trends VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (tid, cid, g["prediction"], year, _horizon(year), g["year_reason"],
                     ",".join(dict.fromkeys(g["categories"])), g["type"], g["evidence_query"],
                     g["wikipedia_article"] or None, len(votes), g.get("scope", "in")))
        con.executemany("INSERT OR REPLACE INTO trend_votes_raw VALUES (?,?,?,?,?)",
                        [(tid, v["statement_id"], v["stance"], v["firmness"], v["reason"]) for v in votes])
    missing = valid - seen
    if missing and groups:  # a statement the model left out keeps no vote, but stays in the first group's record
        tid = cid.replace("K", "T") + ("" if len(groups) == 1 else "-01")
        con.executemany("INSERT OR REPLACE INTO trend_votes_raw VALUES (?,?,?,?,?)",
                        [(tid, s, "no_view", "qualified", "not judged by the model") for s in missing])


def trend_conviction(con):
    weights = conviction.track_weights(con)
    rows = pd.read_sql("""
        SELECT tv.trend_id AS prediction_id, COALESCE(s.voice_id, s.expert_id) voice, s.statement_id, tv.stance,
               tv.firmness, s.stated_probability prob, s.deadline said_year, s.deadline_basis basis, t.year, a.published_at, a.site,
               sa.category source_kind, e.name, e.type vtype, e.affiliation, e.kind vkind
        FROM trend_votes_raw tv JOIN trends t USING (trend_id) JOIN statements s USING (statement_id)
        JOIN experts e ON e.expert_id = COALESCE(s.voice_id, s.expert_id)
        JOIN articles a USING (article_id) LEFT JOIN site_authority sa ON sa.site = a.site
        WHERE tv.stance != 'no_view'""", con)
    rows = rows[~rows.source_kind.isin(config.CONVICTION_EXCLUDE_SOURCES)]
    rows = rows.sort_values("published_at", na_position="first")
    latest = rows.groupby(["prediction_id", "voice"]).tail(1).copy()
    latest["voice"] = conviction._collapse_affiliated(latest)
    latest = latest.sort_values("published_at", na_position="first").groupby(["prediction_id", "voice"]).tail(1)
    per_site = latest.groupby(["prediction_id", "site"]).voice.transform("count")
    latest = latest[~((latest.vkind == "media_outlet") & (per_site > 1))]

    out, agg = [], {}
    for r in latest.itertuples():
        stance = "support" if r.stance == "supports" else "oppose"
        # A stated probability is used only when it was given for the same year as the trend line.
        same_year = (r.said_year or "")[:4] == (r.year or "") and r.year
        pts, basis = conviction._points(stance, r.firmness, r.prob if same_year else "")
        w = weights.get(r.voice, 1.0)
        if r.vkind == "unnamed" or r.basis == "beyond_2030":  # kept, at half weight (user decision 2026-12-25)
            w *= 0.5
        out.append((r.prediction_id, r.voice, r.statement_id, stance, pts, basis, round(w, 4)))
        a = agg.setdefault(r.prediction_id, [50.0, 1.0, 0, 0, 0])
        a[0] += w * pts
        a[1] += w
        a[2 if stance == "support" else 3] += 1
        a[4] += r.voice in weights
    pd.DataFrame(out, columns=["trend_id", "voice", "statement_id", "stance", "points", "basis", "weight"]) \
        .to_sql("trend_votes", con, if_exists="replace", index=False)
    t = pd.read_sql("SELECT trend_id, horizon FROM trends", con)
    t["conviction"] = t.trend_id.map(lambda k: round(agg[k][0] / agg[k][1], 1) if k in agg else 50.0)
    for i, col in enumerate(["supporters", "opponents", "voices_with_record"], start=2):
        t[col] = t.trend_id.map(lambda k: agg.get(k, [0] * 5)[i if i < 4 else 4])
    t.to_sql("trend_conviction", con, if_exists="replace", index=False)
    con.commit()
    print(f"trend_conviction: {len(t)} trends; {int((t.supporters + t.opponents > 0).sum())} with at least one voice")


MERGE_CANDIDATE_CUT = 0.30  # complete linkage on line texts with the same year: candidate groups for Haiku

MERGE_SCHEMA = llm.obj({"groups": {"type": "array", "items": llm.obj({
    "trend_ids": {"type": "array", "items": {"type": "string"}}, "reason": {"type": "string"}})}})

MERGE_PROMPT = """These prediction lines share a year and look alike. Return ONLY groups of two or more IDs that make the
same prediction: the same outcome a reader would watch for. Wording differences are fine. Different outcomes,
thresholds or subjects are different predictions (e.g. "AI writes most code" vs "most people write with AI").
When unsure, do not group.

{rows}"""


def trend_merge(con):
    """Combine lines that say the same thing with the same year but came from different clusters (e.g. several
    'AGI is achieved by 2029' lines). Candidates by embedding, confirmed by Haiku. Judged views move to the line
    with the most views; merged lines are listed in trend_merges."""
    from sklearn.cluster import AgglomerativeClustering
    from . import analyze
    t = pd.read_sql("SELECT trend_id, prediction, COALESCE(year, '') year, scope, statements FROM trends ORDER BY trend_id", con)
    con.execute("CREATE TABLE IF NOT EXISTS trend_merges (merged TEXT PRIMARY KEY, into_trend TEXT, prediction TEXT, reason TEXT)")
    X = analyze.embed(t.prediction.tolist())
    cands = []
    for _, g in t.groupby(["year", "scope"]):
        if len(g) < 2:
            continue
        idx = list(g.index)
        lab = AgglomerativeClustering(n_clusters=None, distance_threshold=MERGE_CANDIDATE_CUT, metric="cosine",
                                      linkage="complete").fit_predict(X[idx])
        for l in set(lab):
            m = [idx[i] for i in range(len(idx)) if lab[i] == l]
            if len(m) > 1:
                cands.append(m)
    merged = 0
    size = dict(zip(t.trend_id, t.statements))
    text = dict(zip(t.trend_id, t.prediction))
    for m in cands:
        ids = [t.trend_id[i] for i in m]
        rows = "\n".join(f"- {k}: {text[k]}" for k in ids)
        data = None
        for attempt in range(3):  # a network blip must not stop the merge
            try:
                data, _ = llm.call_json(con, "trend_merge", ids[0], MERGE_PROMPT.format(rows=rows), MERGE_SCHEMA, timeout=60)
                break
            except Exception as e:
                print(f"  merge call retry {attempt + 1}: {type(e).__name__}", flush=True)
        for grp in (data or {}).get("groups", []):
            g = [k for k in dict.fromkeys(grp["trend_ids"]) if k in ids and k in size]
            if len(g) < 2:
                continue
            keep = max(g, key=lambda k: (size[k], k))
            for a in g:
                if a == keep:
                    continue
                con.execute("UPDATE OR IGNORE trend_votes_raw SET trend_id=? WHERE trend_id=?", (keep, a))
                con.execute("DELETE FROM trend_votes_raw WHERE trend_id=?", (a,))
                con.execute("INSERT OR REPLACE INTO trend_merges VALUES (?,?,?,?)", (a, keep, text[a], grp["reason"]))
                con.execute("DELETE FROM trends WHERE trend_id=?", (a,))
                size.pop(a)
                merged += 1
    con.execute("UPDATE trends SET statements = (SELECT count(*) FROM trend_votes_raw v WHERE v.trend_id = trends.trend_id)")
    con.commit()
    print(f"trend_merge: {len(cands)} candidate groups, {merged} lines merged; "
          f"{con.execute('SELECT count(*) FROM trends').fetchone()[0]} lines remain")


ATTACH_SIM = 1 - CUT  # a new view joins the closest existing cluster when its centroid is this close (cosine 0.55)


def trend_attach(con):
    """Step C: attach new views to existing clusters (IDs and cached lines stay stable). A new view joins the
    nearest cluster if its centroid is within the 0.45 cut; the rest are clustered among themselves (same rules).
    Clusters that gained views lose their lines so the next trend_canon rewrites them."""
    from . import analyze
    s = pd.read_sql("SELECT s.statement_id, s.outcome, tc.cluster_id FROM statements s LEFT JOIN trend_clusters tc USING (statement_id)", con)
    X = analyze.embed(s.outcome.tolist())
    old, new = s[s.cluster_id.notna()], s[s.cluster_id.isna()]
    ids = sorted(old.cluster_id.unique())
    C = np.vstack([X[old.index[old.cluster_id == c]].mean(axis=0) for c in ids])
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    sims = X[new.index] @ C.T
    best, score = sims.argmax(axis=1), sims.max(axis=1)
    attach = {sid: ids[b] for sid, b, sc in zip(new.statement_id, best, score) if sc >= ATTACH_SIM}
    rest = new[~new.statement_id.isin(attach)]
    lab = _agglo(X[rest.index], CUT).astype(object) if len(rest) else []
    nxt = int(max(ids)[1:]) + 1
    names = {}
    for sid, l in zip(rest.statement_id, lab):
        names.setdefault(l, f"K{nxt + len(names):04d}")
        attach[sid] = names[l]
    con.executemany("INSERT INTO trend_clusters (cluster_id, statement_id) VALUES (?,?)", [(c, sid) for sid, c in attach.items()])
    touched = {c for c in attach.values() if c in set(ids)}
    for c in touched:
        con.execute("DELETE FROM trend_votes_raw WHERE trend_id IN (SELECT trend_id FROM trends WHERE cluster_id=?)", (c,))
        con.execute("DELETE FROM trends WHERE cluster_id=?", (c,))
    con.commit()
    print(f"trend_attach: {len(new)} new views; {len(new) - len(rest)} joined {len(touched)} existing clusters; "
          f"{len(rest)} formed {len(names)} new clusters")


LENS_SCHEMA = llm.obj({"items": {"type": "array", "items": llm.obj({
    "trend_id": {"type": "string"},
    "lens": {"type": "string", "enum": ["technology", "enterprise", "society"]},
})}})

LENS_PROMPT = """Tag each AI prediction with ONE lens:
technology = how AI itself changes: models (small, open-weight, local, new architectures, world models), how they are
  built, trained and run (inference, chips, efficiency, edge), what AI can do (AGI, reasoning, agents' abilities,
  voice, video, robotics), AI research progress, AI safety and security of AI systems
enterprise = how organisations adopt, govern, buy or manage AI (pilots to production, governance functions, ROI,
  AI FinOps, workforce plans, vendor choices)
society = economy, jobs, markets and funding, regulation and policy, public life, risks to society

{rows}"""


def trend_lens(con, batch=60):
    con.execute("CREATE TABLE IF NOT EXISTS trend_lens (trend_id TEXT PRIMARY KEY, lens TEXT)")
    rows = con.execute("""SELECT trend_id, prediction FROM trends WHERE scope='in'
                          AND trend_id NOT IN (SELECT trend_id FROM trend_lens) ORDER BY trend_id""").fetchall()
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        data, _ = llm.call_json(con, "trend_lens", part[0][0], LENS_PROMPT.format(
            rows="\n".join(f"- {r[0]}: {r[1]}" for r in part)), LENS_SCHEMA)
        valid = {r[0] for r in part}
        con.executemany("INSERT OR REPLACE INTO trend_lens VALUES (?,?)",
                        [(it["trend_id"], it["lens"]) for it in (data or {}).get("items", []) if it["trend_id"] in valid])
        con.commit()
    print("trend_lens:", dict(con.execute("SELECT lens, count(*) FROM trend_lens GROUP BY 1").fetchall()))


CLUSTER_MERGE_CUT = 0.40  # complete linkage on headline lines with the same year: candidates for Haiku

CLUSTER_MERGE_PROMPT = """These AI prediction headlines look alike (their years may differ). A reader of a trends article wants the
general prediction, not fine print. Return groups of two or more IDs that make the same general prediction: the same
capability, shift or event, even if one says "most" and another "nearly all", the years differ, or the wording
and detail differ.
Keep apart predictions about different things (e.g. "AI writes most code" vs "most people write with AI", or
"robots in factories" vs "robots in homes"). Put the IDs in trend_ids.

{rows}"""


def cluster_merge(con):
    """Merge clusters whose headline lines make the same prediction (same year), so voices and topic evidence are
    counted once. The smaller cluster's views and lines move into the larger one; logged in cluster_merges."""
    from sklearn.cluster import AgglomerativeClustering
    from . import analyze
    h = pd.read_sql("""SELECT t.cluster_id, t.trend_id, t.prediction, COALESCE(t.year, '') year,
                              (SELECT count(*) FROM trend_clusters tc WHERE tc.cluster_id = t.cluster_id) size
                       FROM trends t WHERE t.scope = 'in' AND t.trend_id = (SELECT t2.trend_id FROM trends t2
                         WHERE t2.cluster_id = t.cluster_id AND t2.scope = 'in' ORDER BY t2.statements DESC, t2.trend_id LIMIT 1)""", con)
    con.execute("CREATE TABLE IF NOT EXISTS cluster_merges (merged TEXT PRIMARY KEY, into_cluster TEXT, headline TEXT, reason TEXT)")
    X = analyze.embed(h.prediction.tolist())
    merged, alive = 0, set(h.cluster_id)
    size = dict(zip(h.cluster_id, h["size"]))
    text = dict(zip(h.cluster_id, h.prediction))
    for _, g in h.groupby(lambda i: 0):  # all years together: the general prediction matters, not the year
        if len(g) < 2:
            continue
        idx = list(g.index)
        lab = AgglomerativeClustering(n_clusters=None, distance_threshold=CLUSTER_MERGE_CUT, metric="cosine",
                                      linkage="complete").fit_predict(X[idx])
        for l in set(lab):
            m = [h.cluster_id[idx[i]] for i in range(len(idx)) if lab[i] == l]
            if len(m) < 2:
                continue
            rows = "\n".join(f"- {c}: {text[c]}" for c in m)
            prompt = CLUSTER_MERGE_PROMPT.format(rows=rows)
            data = None
            for attempt in range(3):
                try:
                    data, _ = llm.call_json(con, "cluster_merge", m[0], prompt, MERGE_SCHEMA, timeout=60)
                    break
                except Exception as e:
                    print(f"  retry {attempt + 1}: {type(e).__name__}", flush=True)
            for grp in (data or {}).get("groups", []):
                ids = [c for c in dict.fromkeys(grp["trend_ids"]) if c in m and c in alive]
                if len(ids) < 2:
                    continue
                keep = max(ids, key=lambda c: (size[c], c))
                for c in ids:
                    if c == keep:
                        continue
                    con.execute("UPDATE trend_clusters SET cluster_id=? WHERE cluster_id=?", (keep, c))
                    con.execute("UPDATE trends SET cluster_id=? WHERE cluster_id=?", (keep, c))
                    con.execute("INSERT OR REPLACE INTO cluster_merges VALUES (?,?,?,?)", (c, keep, text[c], grp["reason"]))
                    size[keep] += size[c]
                    alive.discard(c)
                    merged += 1
    con.commit()
    print(f"cluster_merge: {merged} clusters merged into others; {len(alive)} in-scope clusters remain")


DETACH_SCHEMA = llm.obj({"clusters": {"type": "array", "items": llm.obj({
    "cluster_id": {"type": "string"},
    "off_topic_line_ids": {"type": "array", "items": {"type": "string"}},
})}})

DETACH_PROMPT = """Each block is one trend: a headline prediction and other lines grouped with it. For each trend, list the
IDs of lines that are NOT about the same thing as the headline (a different subject, capability or shift), so they
can stand on their own. Lines that are a variant, a step towards, a timing view or a consequence of the headline's
subject belong and must NOT be listed. When unsure, keep the line (do not list it).

{blocks}"""


def trend_detach(con, batch=8):
    """Lines grouped with a trend but about something else become their own trend (one per line)."""
    t = pd.read_sql("SELECT trend_id, cluster_id, prediction, statements FROM trends WHERE scope='in'", con)
    t = t.sort_values(["cluster_id", "statements", "trend_id"], ascending=[True, False, True])
    multi = [g for _, g in t.groupby("cluster_id") if len(g) > 1]
    nxt = int(con.execute("SELECT max(CAST(substr(cluster_id, 2) AS INTEGER)) FROM trend_clusters").fetchone()[0]) + 1
    moved = 0
    for i in range(0, len(multi), batch):
        part = multi[i:i + batch]
        blocks = "\n\n".join(f"Trend {g.cluster_id.iloc[0]}\nHEADLINE {g.trend_id.iloc[0]}: {g.prediction.iloc[0]}\n"
                             + "\n".join(f"- {r.trend_id}: {r.prediction}" for r in g.iloc[1:].itertuples()) for g in part)
        data = None
        for attempt in range(3):
            try:
                data, _ = llm.call_json(con, "trend_detach", part[0].cluster_id.iloc[0], DETACH_PROMPT.format(blocks=blocks),
                                        DETACH_SCHEMA, timeout=90)
                break
            except llm.BudgetExceeded:
                raise
            except Exception as e:
                print(f"  retry {attempt + 1}: {type(e).__name__}", flush=True)
        valid = {g.cluster_id.iloc[0]: set(g.trend_id.iloc[1:]) for g in part}
        for c in (data or {}).get("clusters", []):
            for tid in c["off_topic_line_ids"]:
                if tid not in valid.get(c["cluster_id"], set()):
                    continue
                new = f"K{nxt:04d}"
                nxt += 1
                con.execute("""UPDATE trend_clusters SET cluster_id=? WHERE statement_id IN
                               (SELECT statement_id FROM trend_votes_raw WHERE trend_id=?)""", (new, tid))
                con.execute("UPDATE trends SET cluster_id=? WHERE trend_id=?", (new, tid))
                moved += 1
        con.commit()
    print(f"trend_detach: {len(multi)} multi-line trends checked; {moved} off-topic lines now stand alone")


OPPOSITE_PROMPT = """Each block is one trend: a headline prediction and other lines grouped with it. For each trend, list the
IDs of lines that predict the OPPOSITE of the headline or an outcome that contradicts it (e.g. headline "the US keeps
its lead over China" and line "China becomes the leader"; headline "AI agents go mainstream" and line "agent
projects mostly fail"). Lines that agree, add detail or give different timing are NOT opposite. When unsure, do not
list. Put the IDs in off_topic_line_ids.

{blocks}"""


def trend_opposites(con, batch=8):
    """Lines that predict the opposite of their trend's headline move out together into one new trend, so their
    voices back the opposite prediction instead of being counted as support for the headline."""
    t = pd.read_sql("SELECT trend_id, cluster_id, prediction, statements FROM trends WHERE scope='in'", con)
    t = t.sort_values(["cluster_id", "statements", "trend_id"], ascending=[True, False, True])
    multi = [g for _, g in t.groupby("cluster_id") if len(g) > 1]
    nxt = int(con.execute("SELECT max(CAST(substr(cluster_id, 2) AS INTEGER)) FROM trend_clusters").fetchone()[0]) + 1
    con.execute("CREATE TABLE IF NOT EXISTS trend_splits (trend_id TEXT PRIMARY KEY, from_cluster TEXT, to_cluster TEXT, reason TEXT)")
    moved = 0
    for i in range(0, len(multi), batch):
        part = multi[i:i + batch]
        blocks = "\n\n".join(f"Trend {g.cluster_id.iloc[0]}\nHEADLINE {g.trend_id.iloc[0]}: {g.prediction.iloc[0]}\n"
                             + "\n".join(f"- {r.trend_id}: {r.prediction}" for r in g.iloc[1:].itertuples()) for g in part)
        data = None
        for attempt in range(3):
            try:
                data, _ = llm.call_json(con, "trend_opposites", part[0].cluster_id.iloc[0],
                                        OPPOSITE_PROMPT.format(blocks=blocks), DETACH_SCHEMA, timeout=90)
                break
            except llm.BudgetExceeded:
                raise
            except Exception as e:
                print(f"  retry {attempt + 1}: {type(e).__name__}", flush=True)
        valid = {g.cluster_id.iloc[0]: set(g.trend_id.iloc[1:]) for g in part}
        for c in (data or {}).get("clusters", []):
            ids = [x for x in c["off_topic_line_ids"] if x in valid.get(c["cluster_id"], set())]
            if not ids:
                continue
            new = f"K{nxt:04d}"
            nxt += 1
            for tid in ids:
                con.execute("""UPDATE trend_clusters SET cluster_id=? WHERE statement_id IN
                               (SELECT statement_id FROM trend_votes_raw WHERE trend_id=?)""", (new, tid))
                con.execute("UPDATE trends SET cluster_id=? WHERE trend_id=?", (new, tid))
                con.execute("INSERT OR REPLACE INTO trend_splits VALUES (?,?,?,?)", (tid, c["cluster_id"], new, "opposite of headline"))
                moved += 1
        con.commit()
    print(f"trend_opposites: {len(multi)} multi-line trends checked; {moved} opposite lines moved into their own trends")
