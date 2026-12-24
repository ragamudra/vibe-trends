"""Stage: write site/data.json for the public page (site/index.html reads it).

Dimension 1 (expert conviction) leads the page: the top N per category x horizon, each with its scored voices,
the worked calculation's inputs, an outcome test and a note on what to watch. Only public, attributable material
goes out: names, short quotes or paraphrases, links and numbers. No article text.
"""
import json
from collections import defaultdict

import pandas as pd

from . import config, db

SITE = config.ROOT / "site"
TOP_N = 5


def build(con):
    SITE.mkdir(exist_ok=True)
    conv = pd.read_sql("SELECT * FROM conviction WHERE horizon IN ('Short term', 'Long term')", con)
    tags = defaultdict(lambda: defaultdict(list))
    for r in con.execute("SELECT prediction_id, tag_type, tag_value FROM tags"):
        tags[r[0]][r[1]].append(r[2])
    conv["cats"] = conv.prediction_id.map(lambda p: tags[p]["category"])
    conv = conv.sort_values(["d1", "prediction_id"], ascending=[False, True])

    show = set(conv.groupby("horizon").head(TOP_N * 2).prediction_id)  # the "All categories" view
    for code in config.TAXONOMY:
        sub = conv[conv.cats.map(lambda c: code in c)]
        show |= set(sub.groupby("horizon").head(TOP_N).prediction_id)

    votes = defaultdict(list)
    for r in con.execute(f"""
        SELECT cv.prediction_id, cv.points, cv.basis, cv.weight, e.name voice, e.type vtype, e.geography geo,
               s.paraphrase, s.excerpt, s.conditions, s.stance, s.stated_probability, a.canonical_url, a.site, a.published_at,
               sa.category kind
        FROM conviction_votes cv JOIN statements s USING (statement_id) JOIN experts e ON e.expert_id = cv.voice
        JOIN articles a USING (article_id) LEFT JOIN site_authority sa ON sa.site = a.site
        WHERE cv.prediction_id IN ({','.join('?' * len(show))})
        ORDER BY a.published_at DESC""", list(show)):
        votes[r["prediction_id"]].append({
            "voice": r["voice"], "voice_type": r["vtype"], "geo": r["geo"], "points": r["points"], "basis": r["basis"],
            "weight": r["weight"], "said": r["paraphrase"], "quote": r["excerpt"], "condition": r["conditions"] or None,
            "url": r["canonical_url"], "site": r["site"], "published": r["published_at"], "source_kind": r["kind"]})

    pinfo = {r["prediction_id"]: r for r in con.execute(
        f"SELECT * FROM predictions WHERE prediction_id IN ({','.join('?' * len(show))})", list(show))}
    preds = []
    for r in conv[conv.prediction_id.isin(show)].itertuples():
        p = pinfo[r.prediction_id]
        vs = votes.get(r.prediction_id, [])
        preds.append({
            "id": r.prediction_id, "outcome": p["canonical_outcome"], "horizon": r.horizon, "deadline": p["deadline"] or "",
            "d1": r.d1, "categories": sorted(r.cats), "type": (tags[r.prediction_id]["type"] or [""])[0],
            "india": any(v["geo"] == "India" for v in vs), "votes": vs,
            "test": p["resolution_test"] or None, "watch": p["watch"] or None})

    used = {v["voice"] for p in preds for v in p["votes"] if v["weight"] != 1.0}
    tr = []
    for r in con.execute("""SELECT e.name, a.correct, a.partial, a.incorrect, a.unresolved, a.denominator
                            FROM accuracy a JOIN experts e USING (expert_id)
                            WHERE a.basis='pooled_excluding_proxies' AND a.denominator > 0 ORDER BY a.denominator DESC"""):
        c, pa, i, den = r["correct"], r["partial"], r["incorrect"], r["denominator"]
        tr.append({"voice": r["name"], "hits": c, "partial": pa, "misses": i, "unresolved": r["unresolved"], "graded": den,
                   "raw": round((c + .5 * pa) / den, 4), "adjusted": round((c + .5 * pa + 5) / (den + 10), 4),
                   "weight": round(2 * (c + .5 * pa + 5) / (den + 10), 4), "used": r["name"] in used})

    q = lambda sql: con.execute(sql).fetchone()[0]
    meta = {
        "run_id": config.RUN_ID, "from": config.FROM, "through": config.THROUGH, "generated": db.now(),
        "queries": q("SELECT count(*) FROM queries WHERE status='done'"),
        "articles": q("SELECT count(*) FROM articles WHERE extract_status='done'"),
        "voices": q("SELECT count(DISTINCT COALESCE(voice_id, expert_id)) FROM statements"),
        "predictions": q("SELECT count(*) FROM predictions"), "top_n": TOP_N,
        "categories": config.TAXONOMY,
    }
    (SITE / "data.json").write_text(json.dumps({"meta": meta, "predictions": preds, "track_records": tr},
                                               ensure_ascii=False, separators=(",", ":")))
    print(f"site: {len(preds)} predictions shown -> {SITE / 'data.json'} ({(SITE / 'data.json').stat().st_size // 1024} KB)")
