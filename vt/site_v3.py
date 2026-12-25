"""Stage: data.json for the V3 article page ("trend of trends"), one entry per cluster.

The page opens with the funnel, then technology-shift clusters by horizon (2027, 2028-2030, after 2030, no date),
then a short enterprise and society section. Each cluster: its headline line, its other lines, its voices, why that
year, and the summed evidence in plain words. The ranking score (all features, weights applied) sets the order and a
plain signal label; the number itself is not shown.
"""
import json

import pandas as pd

from . import config, db

SITE = config.ROOT / "site"
HORIZONS = [("Short term", "2027"), ("Long term", "2028–2030"), ("After 2030", "After 2030"), ("No deadline", "No date given")]
PER_HORIZON = {"Short term": 12, "Long term": 12, "After 2030": 5, "No deadline": 6}
PER_CAT, PER_OTHER_LENS = 5, 6


def _num(x, pct=False):
    if x is None or pd.isna(x):
        return None
    return round(float(x) * 100) if pct else int(round(float(x)))


def build(con):
    SITE.mkdir(exist_ok=True)
    q = lambda sql: con.execute(sql).fetchone()[0]
    cs = pd.read_sql("""SELECT cs.*, t.horizon, t.year, t.year_reason, t.categories FROM cluster_scores cs
                        JOIN trends t ON t.trend_id = cs.headline""", con)
    cs["cats"] = cs.categories.fillna("").str.split(",")
    # Page rules: deadlines already passed stay in the data only; so do trends backed only by unnamed sources.
    cs = cs[~cs.year.fillna("").map(lambda y: y.isdigit() and int(y) < 2027)]
    named = {r[0] for r in con.execute("""SELECT DISTINCT t.cluster_id FROM trend_votes tv JOIN trends t USING (trend_id)
                                          JOIN experts e ON e.expert_id = tv.voice WHERE COALESCE(e.kind, '') != 'unnamed'""")}
    cs = cs[cs.cluster_id.isin(named)]
    q1, q2 = cs.score.quantile([0.5, 0.85])
    cs["signal"] = cs.score.map(lambda v: "Strong signal" if v >= q2 else "Moderate signal" if v >= q1 else "Early signal")
    cs = cs.sort_values("score", ascending=False)

    show = set()
    tech = cs[cs.lens == "technology"]
    for h, _ in HORIZONS:
        sub = tech[tech.horizon == h]
        show |= set(sub.head(PER_HORIZON[h]).cluster_id)
        for code in config.TAXONOMY:
            show |= set(sub[sub.cats.map(lambda c: code in c)].head(PER_CAT if h in ("Short term", "Long term") else 2).cluster_id)
    for lens in ("enterprise", "society"):
        show |= set(cs[cs.lens == lens].head(PER_OTHER_LENS).cluster_id)
        for code in config.TAXONOMY:
            show |= set(cs[(cs.lens == lens) & cs.cats.map(lambda c: code in c)].head(2).cluster_id)
    cs = cs[cs.cluster_id.isin(show)]
    ph = ",".join("?" * len(show))

    lines = {}
    for r in con.execute(f"""SELECT t.cluster_id, t.trend_id, t.prediction, t.year, c.supporters, c.opponents
                             FROM trends t JOIN trend_conviction c USING (trend_id)
                             WHERE t.scope = 'in' AND t.cluster_id IN ({ph}) ORDER BY c.supporters + c.opponents DESC""", list(show)):
        lines.setdefault(r["cluster_id"], []).append({"id": r["trend_id"], "line": r["prediction"], "year": r["year"] or "",
                                                      "yes": r["supporters"], "no": r["opponents"]})
    votes = {}
    for r in con.execute(f"""
        SELECT t.cluster_id, tv.trend_id, tv.stance, COALESCE(v.name, e.name) voice, e.kind, s.paraphrase, s.deadline,
               s.deadline_basis, a.canonical_url, a.site, a.published_at
        FROM trend_votes tv JOIN trends t USING (trend_id) JOIN statements s USING (statement_id)
        JOIN experts e ON e.expert_id = s.expert_id LEFT JOIN experts v ON v.expert_id = s.voice_id
        JOIN articles a USING (article_id)
        WHERE t.scope = 'in' AND t.cluster_id IN ({ph}) ORDER BY t.statements DESC, a.published_at DESC""", list(show)):
        seen = votes.setdefault(r["cluster_id"], [])
        if any(x["voice"] == r["voice"] for x in seen):  # each voice once per trend: its view on the most-viewed line
            continue
        seen.append({
            "voice": r["voice"], "stance": r["stance"], "said": r["paraphrase"], "year": r["deadline"] or "",
            "url": r["canonical_url"], "site": r["site"], "date": r["published_at"], "line": r["trend_id"],
            "half": r["kind"] == "unnamed" or r["deadline_basis"] == "beyond_2030"})
    for c in votes:
        votes[c].sort(key=lambda x: x["stance"] != "support")
    applied = {}
    if q("SELECT count(*) FROM sqlite_master WHERE name='trend_evidence'"):
        for r in con.execute(f"""SELECT t.cluster_id, e.applied_direction, e.applied_note, e.applied_detail, e.applied_relevance
                                 FROM trend_evidence e JOIN trends t USING (trend_id)
                                 WHERE t.cluster_id IN ({ph}) AND e.applied_relevance IN ('direct', 'topic')
                                 ORDER BY t.statements DESC""", list(show)):
            if r["cluster_id"] in applied:
                continue
            d = json.loads(r["applied_detail"])
            links = [x["url"] for x in (d["deployments"] + d["funding"] + d["investing"]) if x.get("url")][:3] or d["urls"][:2]
            applied[r["cluster_id"]] = {"note": r["applied_note"], "links": list(dict.fromkeys(links))}

    preds = []
    for r in cs.itertuples():
        a = applied.get(r.cluster_id)
        direction = None if pd.isna(r.direction) else ("toward" if r.direction > 0.6 else "against" if r.direction < 0.4 else "neither")
        vs = votes.get(r.cluster_id, [])
        preds.append({
            "id": r.cluster_id, "line": r.prediction, "year": r.year or "", "horizon": r.horizon, "lens": r.lens,
            "categories": [c for c in r.cats if c],
            "yes": sum(v["stance"] == "support" for v in vs), "no": sum(v["stance"] == "oppose" for v in vs),
            "signal": r.signal, "rank_value": r.score, "why_year": r.year_reason, "lines": lines.get(r.cluster_id, []),
            "votes": vs, "years_given": sorted({v["year"][:4] for v in vs if v["year"][:4].isdigit()}),
            "evidence": {
                "research": {"growth": _num(r.research_growth, True), "count": _num(r.research_this_year), "new": bool(r.research_new_topic)},
                "developer": {"growth": _num(r.developer_growth, True), "count": _num(r.developer_this_year), "new": bool(r.developer_new_topic)},
                "community": {"growth": _num(r.community_growth, True), "count": _num(r.community_this_year), "new": bool(r.community_new_topic)},
                "public": {"growth": _num(r.public_growth, True), "new": bool(r.public_new_topic)},
                "applied": None if direction is None else {"direction": direction, "note": (a or {}).get("note", ""),
                                                           "links": (a or {}).get("links", [])}},
        })

    meta = {
        "run_id": config.RUN_ID, "from": config.FROM, "through": config.THROUGH, "generated": db.now(),
        "funnel": [
            ["Searches", q("SELECT count(*) FROM queries WHERE status='done'")],
            ["Articles found", q("SELECT count(*) FROM articles")],
            ["Articles read", q("SELECT count(*) FROM articles WHERE v3_status IN ('done','no_claims')")],
            ["Views on where AI is heading", q("SELECT count(*) FROM statements")],
            ["Distinct voices", q("SELECT count(DISTINCT voice_id) FROM statements")],
            ["Trends (groups of similar views)", q("SELECT count(*) FROM cluster_scores")],
            ["Technology trends", q("SELECT count(*) FROM cluster_scores WHERE lens='technology'")],
        ],
        "categories": config.TAXONOMY, "weights": [[k, label, w] for k, label, w, _, _ in config.SCORE_GROUPS if w],
        "horizons": HORIZONS, "data_url": None,
    }
    (SITE / "data.json").write_text(json.dumps({"meta": meta, "predictions": preds}, ensure_ascii=False, separators=(",", ":")))
    print(f"site_v3: {len(preds)} clusters shown -> {SITE / 'data.json'} ({(SITE / 'data.json').stat().st_size // 1024} KB)")
