"""Stage: the public dataset workbook for the V3 article (one row per prediction line, one row per judged view)."""
import json

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import config

OUT_NAME = "Vibe_Trends_2027_dataset.xlsx"


def build(con):
    q = lambda sql: con.execute(sql).fetchone()[0]
    funnel = pd.DataFrame([
        ("Web searches", q("SELECT count(*) FROM queries WHERE status='done'"), "Broad year-end AI prediction searches plus one per named expert or institution"),
        ("Articles found", q("SELECT count(*) FROM articles"), "Distinct pages published 1 Oct - 24 Dec 2026"),
        ("Articles read", q("SELECT count(*) FROM articles WHERE v3_status IN ('done','no_claims')"), "Content farms, duplicates and out-of-window pages were not read"),
        ("Views on where AI is heading", q("SELECT count(*) FROM statements"), "Forecasts and trend claims, each with speaker, quote, year and link"),
        ("Distinct voices", q("SELECT count(DISTINCT voice_id) FROM statements"), "People and organisations after merging aliases"),
        ("Groups of similar views", q("SELECT count(DISTINCT cluster_id) FROM trend_clusters"), "Hierarchical clustering, cut 0.45; groups over 40 re-cut at 0.35"),
        ("Prediction lines", q("SELECT count(*) FROM trends"), "One line and one year per group (after merging near-duplicates)"),
        ("In-scope lines with a counted voice", q("""SELECT count(*) FROM trends t JOIN trend_conviction c USING (trend_id)
                                                   WHERE t.scope='in' AND c.supporters + c.opponents > 0"""), "The lines ranked on the page"),
    ], columns=["Step", "Count", "What it means"])

    ev_cols = ""
    if q("SELECT count(*) FROM sqlite_master WHERE name='trend_evidence'"):
        ev_cols = """, e.research_growth, e.research_est_cur, e.developer_growth, e.developer_est_cur, e.community_growth,
                     e.community_est_cur, e.public_growth, e.applied_direction, e.applied_relevance, e.applied_note"""
    preds = pd.read_sql(f"""
        SELECT t.trend_id, t.prediction, t.year, t.horizon, t.categories, t.type, c.supporters, c.opponents,
               t.cluster_id, t.year_reason, t.evidence_query {ev_cols}
        FROM trends t JOIN trend_conviction c USING (trend_id)
        {'LEFT JOIN trend_evidence e USING (trend_id)' if ev_cols else ''}
        WHERE t.scope = 'in' ORDER BY t.cluster_id, c.supporters DESC""", con)
    preds["categories"] = preds.categories.fillna("").map(lambda c: "; ".join(config.TAXONOMY.get(x, x) for x in c.split(",") if x))
    for c in ("research_growth", "developer_growth", "community_growth", "public_growth"):
        if c in preds:
            preds[c] = (preds[c] * 100).round(0)
    preds = preds.rename(columns={
        "trend_id": "ID", "prediction": "Prediction", "year": "Year", "horizon": "Horizon", "categories": "Categories",
        "type": "Type", "supporters": "Voices yes", "opponents": "Voices no", "cluster_id": "Trend ID", "year_reason": "Why this year",
        "evidence_query": "Search keywords", "research_growth": "Papers growth %", "research_est_cur": "Papers this year (est.)",
        "developer_growth": "GitHub growth %", "developer_est_cur": "New repos this year (est.)",
        "community_growth": "Hacker News growth %", "community_est_cur": "HN stories this year (est.)",
        "public_growth": "Wikipedia views growth %", "applied_direction": "Real world", "applied_relevance": "Real-world relevance",
        "applied_note": "Real-world note"})

    trends = pd.read_sql("""SELECT cs.cluster_id, cs.prediction, cs.lens, t.year, t.horizon, t.categories, cs.lines,
               cs.voices_for, cs.voices_against, cs.track, cs.articles, cs.sites,
               cs.research_this_year, cs.research_last_year, cs.research_growth,
               cs.developer_this_year, cs.developer_last_year, cs.developer_growth,
               cs.community_this_year, cs.community_last_year, cs.community_growth,
               cs.public_this_year, cs.public_last_year, cs.public_growth,
               cs.direction, cs.maturity, cs.deployments, cs.funding, cs.score, cs.signals_missing
        FROM cluster_scores cs JOIN trends t ON t.trend_id = cs.headline ORDER BY cs.score DESC""", con)
    trends["categories"] = trends.categories.fillna("").map(lambda c: "; ".join(config.TAXONOMY.get(x, x) for x in c.split(",") if x))
    for c in ("research_growth", "developer_growth", "community_growth", "public_growth"):
        trends[c] = (trends[c] * 100).round(0)
    trends = trends.rename(columns={
        "cluster_id": "Trend ID", "prediction": "Headline prediction", "lens": "Lens", "year": "Year", "horizon": "Horizon",
        "categories": "Categories", "lines": "Predictions in trend", "voices_for": "1 Voices for", "voices_against": "2 Voices against",
        "track": "3 Track record (past accuracy)", "articles": "4 Articles", "sites": "5 Sites",
        "research_this_year": "6 Papers this year", "research_last_year": "7 Papers last year", "research_growth": "Papers growth %",
        "developer_this_year": "8 New repos this year", "developer_last_year": "9 New repos last year", "developer_growth": "Repos growth %",
        "community_this_year": "10 HN stories this year", "community_last_year": "11 HN stories last year", "community_growth": "HN growth %",
        "public_this_year": "12 Wikipedia views this year", "public_last_year": "13 Wikipedia views last year", "public_growth": "Wikipedia growth %",
        "direction": "14 Real-world direction (0 against - 1 toward)", "maturity": "15 Maturity (0 research - 1 widespread)",
        "deployments": "16 Deployments", "funding": "17 Funding rounds", "score": "Ranking score (0-100)",
        "signals_missing": "Signals missing (counted neutral)"})

    views = pd.read_sql("""
        SELECT tv.trend_id, t.prediction, COALESCE(v.name, e.name) voice, e.kind, s.scope claim_kind, s.deadline,
               tv.stance, tv.firmness, CASE WHEN x.statement_id IS NULL THEN 'no' ELSE 'yes' END counted, x.weight,
               tv.reason, s.paraphrase, s.excerpt, a.site, sa.category site_kind, a.published_at, a.canonical_url
        FROM trend_votes_raw tv JOIN trends t USING (trend_id) JOIN statements s USING (statement_id)
        JOIN experts e ON e.expert_id = s.expert_id LEFT JOIN experts v ON v.expert_id = s.voice_id
        JOIN articles a USING (article_id) LEFT JOIN site_authority sa ON sa.site = a.site
        LEFT JOIN trend_votes x ON x.trend_id = tv.trend_id AND x.statement_id = tv.statement_id
        ORDER BY tv.trend_id, a.published_at""", con).rename(columns={
        "trend_id": "Prediction ID", "prediction": "Prediction", "voice": "Voice", "kind": "Voice kind",
        "claim_kind": "Claim kind", "deadline": "Year they gave", "stance": "Judged against the line",
        "firmness": "Firmness", "counted": "Counted", "weight": "Vote weight", "reason": "Why", "paraphrase": "What they said",
        "excerpt": "Quote", "site": "Site", "site_kind": "Site kind", "published_at": "Published", "canonical_url": "Link"})
    out_scope = pd.read_sql("SELECT trend_id ID, prediction Prediction, year Year, statements Views FROM trends WHERE scope='out'", con)
    merges = pd.read_sql("SELECT merged \"Merged line\", into_trend \"Into\", prediction \"Merged text\", reason \"Why\" FROM trend_merges", con) \
        if q("SELECT count(*) FROM sqlite_master WHERE name='trend_merges'") else pd.DataFrame()
    weights = pd.DataFrame([(label, w, desc) for _, label, w, _, desc in config.SCORE_GROUPS if w],
                           columns=["Signal", "Weight %", "What it measures"])
    readme = pd.DataFrame([
        ("Vibe Trends 2027 · dataset", ""),
        ("What this is", "Everyone's year-end AI predictions, grouped into prediction lines. Not our predictions: the pattern across others'."),
        ("Sources", f"Pages published {config.FROM} to {config.THROUGH}"),
        ("Trends", "One row per trend (a cluster of similar views): all 17 features summed over its predictions, and the ranking score from the weights."),
        ("Predictions", "One row per in-scope prediction line inside the trends, with its own voices and evidence."),
        ("Views", "Every view behind every line: who said it, the year they gave, how it was judged against the line, the quote and the link."),
        ("Out of scope", "Lines set aside: market size, stock markets, chip market share, data-centre build-out, GDP."),
        ("Merged", "Near-duplicate lines combined into one."),
        ("Weights", "How the ranking score is built. A missing signal counts as neutral."),
        ("Method", "https://github.com/ragamudra/vibe-trends/blob/main/docs/ALGORITHM.md"),
    ], columns=["Tab", "Notes"])

    out = config.RUN_DIR / OUT_NAME
    tabs = {"Read me": readme, "Funnel": funnel, "Trends": trends, "Predictions": preds, "Views": views, "Out of scope": out_scope,
            "Merged": merges, "Weights": weights}
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        for name, df in tabs.items():
            df.to_excel(xw, sheet_name=name, index=False)
        wide = {"Prediction", "Headline prediction", "What they said", "Quote", "Why this year", "Real-world note", "Notes", "What it means",
                "Merged text", "What it measures", "Why"}
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            if ws.max_row > 1:
                ws.auto_filter.ref = ws.dimensions
            for i, cell in enumerate(ws[1], 1):
                cell.font, cell.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="103730")
                ws.column_dimensions[get_column_letter(i)].width = 60 if cell.value in wide else 16
    print(f"dataset_v3: {out} ({out.stat().st_size // 1024} KB) " + ", ".join(f"{k} {len(v)}" for k, v in tabs.items()))
    return out
