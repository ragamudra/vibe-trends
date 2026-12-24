"""Stage: write site/data.json for the public page (site/index.html reads it).

Only public, attributable material goes out: prediction text, voices' names, short quotes (<= 40 words, as
extracted), source links, and the evidence numbers. No article text.
"""
import json
from collections import defaultdict

import pandas as pd

from . import config, db

SITE = config.ROOT / "site"


def _num(v):
    try:
        f = float(v)
        return None if f != f else (int(f) if f.is_integer() else round(f, 4))
    except (TypeError, ValueError):
        return None


def build(con):
    SITE.mkdir(exist_ok=True)
    scores = pd.read_sql("SELECT * FROM scores", con).set_index("prediction_id")
    feats = pd.read_sql("SELECT * FROM features", con).set_index("prediction_id")
    tags = defaultdict(lambda: defaultdict(list))
    for r in con.execute("SELECT prediction_id, tag_type, tag_value FROM tags"):
        tags[r[0]][r[1]].append(r[2])

    stmts = defaultdict(list)
    for r in con.execute("""
        SELECT ps.prediction_id, s.stance, s.stated_probability, s.excerpt, s.paraphrase, s.deadline,
               COALESCE(v.name, e.name) voice, COALESCE(v.type, e.type) vtype, COALESCE(v.geography, e.geography) geo,
               a.canonical_url, a.site, a.published_at, sa.category
        FROM prediction_statements ps JOIN statements s USING (statement_id)
        JOIN experts e ON e.expert_id = s.expert_id
        LEFT JOIN experts v ON v.expert_id = s.voice_id
        JOIN articles a USING (article_id) LEFT JOIN site_authority sa ON sa.site = a.site
        ORDER BY a.published_at"""):
        stmts[r["prediction_id"]].append({
            "voice": r["voice"], "voice_type": r["vtype"], "geo": r["geo"], "stance": r["stance"],
            "prob": r["stated_probability"] or None, "quote": r["excerpt"] or r["paraphrase"],
            "url": r["canonical_url"], "site": r["site"], "published": r["published_at"],
            "source_kind": r["category"]})

    votes = defaultdict(list)
    for r in con.execute("""SELECT v.prediction_id, v.stance, e.name, e.type, e.geography FROM votes v
                            JOIN experts e USING (expert_id)"""):
        votes[r[0]].append({"name": r[2], "type": r[3], "geo": r[4], "stance": r[1]})

    groups = [{"key": k, "label": lbl, "weight": w, "about": desc} for k, lbl, w, _, desc in config.SCORE_GROUPS]
    ev_cols = {
        "papers": "openalex_papers_current", "papers_growth": "openalex_papers_growth",
        "citations": "openalex_citations_top50_current", "repos": "github_new_repos_current",
        "repos_growth": "github_new_repos_growth", "stars": "github_stars_top10_new_repos",
        "hn_stories": "hackernews_stories_current", "hn_growth": "hackernews_stories_growth",
        "wiki_views": "wikipedia_pageviews_current", "wiki_growth": "wikipedia_pageviews_growth",
        "deployments": "applied_deployments", "investors": "applied_investing_companies",
        "funding_rounds": "applied_funding_rounds", "track_record": "supporter_pooled_accuracy",
        "authority": "source_authority_max",
    }
    preds = []
    for pid, s in scores.iterrows():
        f = feats.loc[pid] if pid in feats.index else pd.Series(dtype=object)
        vs = votes.get(pid, [])
        preds.append({
            "id": pid, "outcome": s["canonical_outcome"], "horizon": s["horizon"], "deadline": s["deadline"] or "",
            "rank": int(s["score_rank"]), "score": round(float(s["score"]), 4), "support_rank": _num(s["support_rank"]),
            "supporters": int(s["supporters"] or 0), "opponents": int(s["opponents"] or 0),
            "type": (tags[pid]["type"] or [""])[0], "categories": sorted(tags[pid]["category"]),
            "india": any(v["geo"] == "India" for v in vs),
            "groups": {g["key"]: _num(s[f"g_{g['key']}"]) for g in groups},
            "neutral": [x for x in (s["neutral_groups"] or "").split(", ") if x],
            "maturity": (f.get("applied_maturity") if isinstance(f.get("applied_maturity"), str) else None),
            "evidence": {k: _num(f.get(c)) for k, c in ev_cols.items()},
            "voices": vs, "statements": stmts.get(pid, []),
        })

    cov = [dict(r) for r in con.execute("SELECT topic, status, best_similarity, prediction_ids FROM coverage")]
    for c in cov:
        c["prediction_ids"] = [x for x in (c["prediction_ids"] or "").split(",") if x]
    q = lambda sql: con.execute(sql).fetchone()[0]
    meta = {
        "run_id": config.RUN_ID, "from": config.FROM, "through": config.THROUGH, "generated": db.now(),
        "queries": q("SELECT count(*) FROM queries WHERE status='done'"),
        "articles": q("SELECT count(*) FROM articles WHERE extract_status='done'"),
        "articles_found": q("SELECT count(*) FROM articles"),
        "voices": q("SELECT count(DISTINCT COALESCE(voice_id, expert_id)) FROM statements"),
        "india_voices": q("""SELECT count(DISTINCT COALESCE(s.voice_id, s.expert_id)) FROM statements s
                             JOIN experts e ON e.expert_id = COALESCE(s.voice_id, s.expert_id) WHERE e.geography='India'"""),
        "statements": q("SELECT count(*) FROM statements"), "predictions": len(preds),
        "model": config.MODEL, "embed_model": config.EMBED_MODEL,
        "categories": config.TAXONOMY, "groups": groups,
        "gaps": ["Reddit blocked automated search, so community attention uses Hacker News only",
                 "X/Twitter was not collected (paid API)",
                 "Evidence numbers are topic-level keyword counts, not proof about a specific prediction"],
    }
    (SITE / "data.json").write_text(json.dumps({"meta": meta, "predictions": preds, "coverage": cov},
                                               ensure_ascii=False, separators=(",", ":")))
    print(f"site: {len(preds)} predictions -> {SITE / 'data.json'} "
          f"({(SITE / 'data.json').stat().st_size // 1024} KB)")
