"""Stage: export every table to CSV, plus readable Ranks / Short term / Long term views and a summary."""
import csv
import json

from . import config, db

TABLES = ["queries", "results", "articles", "experts", "statements", "exclusions", "clusters", "cluster_members",
          "linkage", "reviews", "predictions", "prediction_statements", "tags", "votes", "ranks", "feature_evidence", "features", "history", "accuracy", "site_authority", "coverage",
          "limitations", "params"]

RANK_VIEW = """
SELECT r.rank AS rank, p.prediction_id AS id, p.canonical_outcome AS prediction, r.support, r.oppose,
       COALESCE(p.horizon, 'Unresolved') AS horizon, p.deadline,
       (SELECT group_concat(tag_value, ', ') FROM tags t WHERE t.prediction_id = p.prediction_id AND tag_type='category') AS categories,
       (SELECT group_concat(e.name, '; ') FROM votes v JOIN experts e USING (expert_id)
         WHERE v.prediction_id = p.prediction_id AND v.stance='support') AS supporters,
       (SELECT group_concat(e.name, '; ') FROM votes v JOIN experts e USING (expert_id)
         WHERE v.prediction_id = p.prediction_id AND v.stance='oppose') AS opponents,
       (SELECT group_concat(e.name || ' (' || v.stance || ')', '; ') FROM votes v JOIN experts e USING (expert_id)
         WHERE v.prediction_id = p.prediction_id AND v.stance NOT IN ('support','oppose')) AS other_views,
       (SELECT count(*) FROM votes v JOIN experts e USING (expert_id)
         WHERE v.prediction_id = p.prediction_id AND v.stance='support' AND e.type='institution') AS institutional_support,
       (SELECT group_concat(statement_id, ', ') FROM prediction_statements ps WHERE ps.prediction_id = p.prediction_id) AS statements,
       (SELECT group_concat(DISTINCT a.canonical_url) FROM prediction_statements ps JOIN statements s USING (statement_id)
         JOIN articles a USING (article_id) WHERE ps.prediction_id = p.prediction_id) AS sources,
       p.timing_flag, p.review_flag
FROM ranks r JOIN predictions p ON p.prediction_id = r.entity_id
WHERE r.entity_type='prediction' AND r.view = ?
ORDER BY r.rank, p.prediction_id"""


def _write(path, cur):
    cols = [d[0] for d in cur.description]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        n = 0
        for row in cur:
            w.writerow(["" if v is None else v for v in row])
            n += 1
    return n


def export(con):
    out = config.RUN_DIR / "export"
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for t in TABLES:
        sql = f"SELECT * FROM {t}" if t != "articles" else \
            "SELECT article_id, canonical_url, title, site, published_at, date_source, in_window, access_status, " \
            "text_source, content_hash, truncated, fetched_at, extract_status, extract_note FROM articles"  # no full text
        if t == "results":
            sql = "SELECT result_id, query_id, raw_url, canonical_url, rank, title, snippet, provider_date, article_id FROM results"
        counts[t] = _write(out / f"{t}.csv", con.execute(sql))
    for view, name in (("overall", "view_ranks"), ("Short term", "view_short_term"), ("Long term", "view_long_term")):
        counts[name] = _write(out / f"{name}.csv", con.execute(RANK_VIEW, (view,)))

    spent = db.spent_usd(con)
    calls = con.execute("SELECT stage, count(*), sum(input_tokens), sum(output_tokens), sum(cost_usd) FROM llm_calls GROUP BY stage").fetchall()
    manifest = {"run_id": config.RUN_ID, "window": [config.FROM, config.THROUGH], "model": config.MODEL,
                "embedding_model": config.EMBED_MODEL, "cluster_threshold": config.CLUSTER_THRESHOLD,
                "exported_at": db.now(), "row_counts": counts,
                "spend_usd": round(spent, 4), "spend_inr": round(spent * config.USD_TO_INR, 2),
                "llm_by_stage": {r[0]: {"calls": r[1], "in": r[2], "out": r[3], "usd": round(r[4], 4)} for r in calls}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
