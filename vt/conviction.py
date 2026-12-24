"""Dimension 1 of 5: expert conviction (modelled on the user's 'Expert conviction' pilot).

points:  a stated probability (0-100) when given; otherwise from stance x strength:
         support  declarative 90 / qualified or conditional 75
         oppose   declarative 10 / qualified or conditional 25
         even 50, below_half 30; unclear -> no vote
weight:  track record = 2 x (correct + 0.5 partial + 5) / (graded + 10); no usable record = 1
score:   (50 + sum(weight x points)) / (1 + sum(weight)); 50 is neutral, one voice per prediction (latest view)
rank:    within each horizon, by the score rounded to one decimal; ties share a rank
Lab targets stay excluded (user decision, 2026-12-25). Strength comes from a Haiku pass over each statement.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import config, db, llm

POINTS = {("support", "declarative"): 90, ("support", "qualified"): 75, ("support", "conditional"): 75,
          ("oppose", "declarative"): 10, ("oppose", "qualified"): 25, ("oppose", "conditional"): 25}
FIXED = {"even": 50, "below_half": 30}

STRENGTH_SCHEMA = llm.obj({"items": {"type": "array", "items": llm.obj({
    "statement_id": {"type": "string"},
    "strength": {"type": "string", "enum": ["declarative", "qualified", "conditional"]},
})}})

STRENGTH_PROMPT = """For each forecast statement, classify how firmly the speaker states it:
declarative = stated as what will happen ("X will happen by 2027")
qualified = hedged timing or likelihood ("likely", "could well", "I expect, though", a range of years, a median estimate)
conditional = depends on a stated assumption ("if labs don't slow down, X")

{rows}"""


def strength(con, batch=40):
    con.execute("CREATE TABLE IF NOT EXISTS statement_strength (statement_id TEXT PRIMARY KEY, strength TEXT)")
    todo = con.execute("""SELECT statement_id, paraphrase, excerpt, conditions, stated_probability FROM statements
                          WHERE statement_id NOT IN (SELECT statement_id FROM statement_strength)
                            AND statement_id IN (SELECT statement_id FROM prediction_statements)
                          ORDER BY statement_id""").fetchall()
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]

    def run(b):
        rows = "\n".join(f"- {s['statement_id']}: \"{s['excerpt'] or s['paraphrase']}\""
                         + (f" [condition: {s['conditions']}]" if s["conditions"] else "") for s in b)
        return b, llm.call_json(con, "strength", b[0]["statement_id"], STRENGTH_PROMPT.format(rows=rows), STRENGTH_SCHEMA)[0]

    with ThreadPoolExecutor(config.LLM_WORKERS) as ex:
        for b, data in ex.map(run, batches):
            valid = {s["statement_id"] for s in b}
            for it in (data or {}).get("items", []):
                if it["statement_id"] in valid:
                    con.execute("INSERT OR REPLACE INTO statement_strength VALUES (?,?)", (it["statement_id"], it["strength"]))
            con.commit()
    print(f"strength: {con.execute('SELECT count(*) FROM statement_strength').fetchone()[0]} statements classified")


def _points(stance, strength_, prob):
    m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", prob or "")
    if m and 0 <= float(m.group(1)) <= 100:
        return float(m.group(1)), "stated probability"
    if stance in FIXED:
        return float(FIXED[stance]), stance.replace("_", " ")
    p = POINTS.get((stance, strength_ or "qualified"))
    return (float(p), f"{stance} · {strength_ or 'qualified'}") if p is not None else (None, "unclear")


def _norm(x):
    return re.sub(r"[^a-z0-9 ]", "", (x or "").lower()).replace(" research", "").replace(" inc", "").strip()


def _collapse_affiliated(df):
    """A person speaking for their organisation and the organisation itself are one voice on a prediction:
    when an individual's affiliation names an institution that also votes on it, keep the institution's vote.
    Two named people from one article stay separate voices (panels, surveys)."""
    out = df["voice"].copy()
    for _, g in df.groupby("prediction_id"):
        inst = {_norm(r.name): r.voice for r in g.itertuples() if r.vtype == "institution"}
        for r in g.itertuples():
            if r.vtype == "individual" and inst:
                aff = _norm(r.affiliation)
                target = next((v for k, v in inst.items() if len(k) > 2 and aff and (k in aff or aff in k)), None)
                if target:
                    out.loc[r.Index] = target
    return out


def track_weights(con):
    acc = pd.read_sql("""SELECT expert_id, correct, partial, incorrect, denominator FROM accuracy
                         WHERE basis='pooled_excluding_proxies'""", con)
    w = {}
    for r in acc.itertuples():
        if r.denominator and r.denominator > 0:
            w[r.expert_id] = 2 * (r.correct + 0.5 * r.partial + 5) / (r.denominator + 10)
    return w


def conviction(con):
    weights = track_weights(con)
    rows = pd.read_sql("""
        SELECT ps.prediction_id, COALESCE(s.voice_id, s.expert_id) voice, s.statement_id, s.stance,
               s.stated_probability prob, st.strength, a.published_at, a.article_id, a.site, sa.category source_kind,
               e.name, e.type vtype, e.affiliation, e.kind vkind
        FROM prediction_statements ps JOIN statements s USING (statement_id)
        JOIN experts e ON e.expert_id = COALESCE(s.voice_id, s.expert_id)
        JOIN articles a USING (article_id) LEFT JOIN statement_strength st USING (statement_id)
        LEFT JOIN site_authority sa ON sa.site = a.site""", con)
    rows = rows[~rows.source_kind.isin(config.CONVICTION_EXCLUDE_SOURCES)]
    rows = rows.sort_values("published_at", na_position="first")
    latest = rows.groupby(["prediction_id", "voice"]).tail(1).copy()  # one vote per voice: its latest view
    latest["voice"] = _collapse_affiliated(latest)

    con.execute("DROP TABLE IF EXISTS conviction_votes")
    con.execute("""CREATE TABLE conviction_votes (prediction_id TEXT, voice TEXT, statement_id TEXT, points REAL,
                   basis TEXT, weight REAL, PRIMARY KEY (prediction_id, voice))""")
    latest = latest.sort_values("published_at", na_position="first").groupby(["prediction_id", "voice"]).tail(1)
    # A media outlet reporting someone else's forecast is not a voice when the same site also names the forecaster.
    per_site = latest.groupby(["prediction_id", "site"]).voice.transform("count")
    latest = latest[~((latest.vkind == "media_outlet") & (per_site > 1))]
    agg = {}
    for r in latest.itertuples():
        pts, basis = _points(r.stance, r.strength, r.prob)
        if pts is None:
            continue
        w = weights.get(r.voice, 1.0)
        con.execute("INSERT INTO conviction_votes VALUES (?,?,?,?,?,?)",
                    (r.prediction_id, r.voice, r.statement_id, pts, basis, round(w, 4)))
        a = agg.setdefault(r.prediction_id, [50.0, 1.0, 0, 0])  # the neutral starting vote
        a[0] += w * pts
        a[1] += w
        a[2] += 1
        a[3] += r.voice in weights

    preds = pd.read_sql("SELECT prediction_id, horizon FROM predictions", con)
    preds["d1"] = preds.prediction_id.map(lambda p: round(agg[p][0] / agg[p][1], 1) if p in agg else 50.0)
    preds["voices_scored"] = preds.prediction_id.map(lambda p: agg.get(p, [0, 0, 0, 0])[2])
    preds["voices_with_record"] = preds.prediction_id.map(lambda p: agg.get(p, [0, 0, 0, 0])[3])
    preds["d1_rank_horizon"] = preds.groupby(preds.horizon.fillna("Unresolved"))["d1"].rank(method="min", ascending=False).astype(int)
    preds["d1_rank_overall"] = preds["d1"].rank(method="min", ascending=False).astype(int)
    preds.to_sql("conviction", con, if_exists="replace", index=False)
    con.commit()
    print(f"conviction: {len(preds)} predictions; {sum(1 for v in agg.values() if v[3])} use a track-record weight")


def scope(con):
    """Evidence is gathered only for the leading candidates: the top N by conviction in each category x horizon."""
    n = config.EVIDENCE_TOP_N
    df = pd.read_sql("""SELECT c.prediction_id, c.horizon, c.d1, t.tag_value cat FROM conviction c
                        JOIN tags t ON t.prediction_id = c.prediction_id AND t.tag_type='category'
                        WHERE c.horizon IN ('Short term', 'Long term')""", con)
    df = df.sort_values(["d1", "prediction_id"], ascending=[False, True])
    keep = df.groupby(["cat", "horizon"]).head(n).prediction_id.unique()
    con.execute("DROP TABLE IF EXISTS evidence_scope")
    con.execute("CREATE TABLE evidence_scope (prediction_id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO evidence_scope VALUES (?)", [(p,) for p in keep])
    con.commit()
    print(f"scope: evidence for {len(keep)} predictions (top {n} per category and horizon)")


TEST_SCHEMA = llm.obj({"items": {"type": "array", "items": llm.obj({
    "prediction_id": {"type": "string"},
    "test": {"type": "string", "description": "2-3 sentences: what dated evidence would show this came true"},
    "watch": {"type": "string", "description": "1-2 sentences: what could make the result misleading or where forecasters set different bars"},
})}})

TEST_PROMPT = """For each AI prediction below, write a proposed outcome test (what dated, checkable evidence would show it
came true by its deadline) and a short note on what to watch for. Plain, concrete language. Do not invent facts.

{rows}"""


def tests(con, per_view=5, batch=10):
    """Outcome tests for the predictions the page shows (top N per category x horizon, plus top overall)."""
    df = pd.read_sql("""SELECT c.prediction_id, c.horizon, c.d1, t.tag_value cat FROM conviction c
                        JOIN tags t ON t.prediction_id = c.prediction_id AND t.tag_type='category'
                        JOIN tags ty ON ty.prediction_id = c.prediction_id AND ty.tag_type='type'
                        WHERE c.horizon IN ('Short term', 'Long term')""", con)
    df = df.sort_values(["d1", "prediction_id"], ascending=[False, True])
    ids = set(df.groupby(["cat", "horizon"]).head(per_view).prediction_id) | set(df.groupby("horizon").head(per_view * 2).prediction_id)
    rows = con.execute(f"""SELECT p.prediction_id, p.canonical_outcome, p.deadline,
                             (SELECT group_concat(s.paraphrase, ' | ') FROM prediction_statements ps
                              JOIN statements s USING (statement_id) WHERE ps.prediction_id = p.prediction_id) said
                           FROM predictions p WHERE p.prediction_id IN ({','.join('?' * len(ids))})""", list(ids)).fetchall()
    batches = [rows[i:i + batch] for i in range(0, len(rows), batch)]

    def run(b):
        text = "\n".join(f"- {r['prediction_id']}: {r['canonical_outcome']} (deadline {r['deadline'] or 'none'}). "
                         f"What sources said: {(r['said'] or '')[:600]}" for r in b)
        return b, llm.call_json(con, "tests", b[0]["prediction_id"], TEST_PROMPT.format(rows=text), TEST_SCHEMA)[0]

    with ThreadPoolExecutor(config.LLM_WORKERS) as ex:
        for b, data in ex.map(run, batches):
            valid = {r["prediction_id"] for r in b}
            for it in (data or {}).get("items", []):
                if it["prediction_id"] in valid:
                    con.execute("UPDATE predictions SET resolution_test=?, watch=? WHERE prediction_id=?",
                                (it["test"], it["watch"], it["prediction_id"]))
            con.commit()
    print(f"tests: outcome tests for {len(rows)} displayed predictions")


MERGE_SCHEMA = llm.obj({"groups": {"type": "array", "items": llm.obj({
    "prediction_ids": {"type": "array", "items": {"type": "string"}},
    "reason": {"type": "string"},
})}})

MERGE_PROMPT = """These AI predictions look alike. Return ONLY groups of two or more IDs that make the same testable
prediction: same outcome, same scope and the same deadline year (a different month or precision in the same year
is fine). Different thresholds, scopes or years are different predictions. When unsure, do not group.

{rows}"""


def dedupe(con):
    """Merge near-identical predictions that review never compared (they sat in different raw clusters)."""
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering
    from . import analyze

    n = config.DEDUPE_TOP_N
    df = pd.read_sql("""SELECT c.prediction_id, c.horizon, c.d1, t.tag_value cat, p.canonical_outcome, p.deadline
                        FROM conviction c JOIN predictions p USING (prediction_id)
                        JOIN tags t ON t.prediction_id = c.prediction_id AND t.tag_type='category'
                        WHERE c.horizon IN ('Short term', 'Long term')""", con)
    df = df.sort_values(["d1", "prediction_id"], ascending=[False, True])
    cand = df.groupby(["cat", "horizon"]).head(n).drop_duplicates("prediction_id")
    merged = 0
    for horizon, g in cand.groupby("horizon"):
        g = g.reset_index(drop=True)
        if len(g) < 2:
            continue
        X = analyze.embed(g.canonical_outcome.tolist())
        labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                         distance_threshold=0.35).fit(X).labels_
        for lab in set(labels):
            idx = np.where(labels == lab)[0]
            if len(idx) < 2:
                continue
            sub = g.iloc[idx]
            rows = "\n".join(f"- {r.prediction_id}: {r.canonical_outcome} (deadline {r.deadline or 'none'})" for r in sub.itertuples())
            data, _ = llm.call_json(con, "dedupe", sub.prediction_id.iloc[0], MERGE_PROMPT.format(rows=rows), MERGE_SCHEMA)
            valid = set(sub.prediction_id)
            for grp in (data or {}).get("groups", []):
                ids = [i for i in dict.fromkeys(grp["prediction_ids"]) if i in valid]
                if len(ids) < 2:
                    continue
                sizes = {i: con.execute("SELECT count(*) FROM prediction_statements WHERE prediction_id=?", (i,)).fetchone()[0] for i in ids}
                keep = max(ids, key=lambda i: (sizes[i], -int(i[1:])))
                for other in ids:
                    if other == keep:
                        continue
                    con.execute("INSERT OR IGNORE INTO prediction_statements SELECT ?, statement_id FROM prediction_statements WHERE prediction_id=?", (keep, other))
                    for t in ("prediction_statements", "tags", "votes", "predictions"):
                        con.execute(f"DELETE FROM {t} WHERE prediction_id=?", (other,))
                    rid = db.next_id(con, "reviews", "review_id", "V", 5)
                    con.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?)",
                                (rid, None, json.dumps([keep, other]), keep, "merge", grp["reason"], config.MODEL))
                    valid.discard(other)
                    merged += 1
    con.commit()
    analyze.rank(con)
    print(f"dedupe: merged {merged} duplicate predictions into others")
