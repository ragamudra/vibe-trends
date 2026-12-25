"""Stage: write the final dataset as a plain workbook for reading and filtering.

Tabs: Read me, Funnel (how many items survived each step), Predictions (one row per distinct prediction),
Statements (one row per forecast found in an article, with who said it and the link) and Voices.
"""
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import config

OUT_NAME = "VT2027_final_dataset.xlsx"


def funnel(con):
    q = lambda sql: con.execute(sql).fetchone()[0]
    rows = [
        ("Search queries run", q("SELECT count(*) FROM queries WHERE status='done'"),
         "Broad AI-forecast searches plus searches for named experts and institutions"),
        ("Search results", q("SELECT count(*) FROM results"), "Links returned by the searches"),
        ("Distinct articles read", q("SELECT count(*) FROM articles"), "After removing duplicate links and copies"),
        ("Articles with at least one forecast", q("SELECT count(*) FROM articles WHERE extract_status='done'"),
         "The rest had no testable forecast, were outside the date window or were blocked sites"),
        ("Sites", q("SELECT count(DISTINCT site) FROM articles WHERE extract_status='done'"), "Publishers of those articles"),
        ("Forecast statements", q("SELECT count(*) FROM statements"), "Each time a named person or organisation predicted an outcome"),
        ("Distinct voices", q("SELECT count(DISTINCT COALESCE(voice_id, expert_id)) FROM statements"),
         "People and organisations, after merging aliases and analysts into their firm"),
        ("Distinct predictions", q("SELECT count(*) FROM predictions"), "Statements about the same outcome grouped together"),
        ("Predictions with 2+ voices", q("""SELECT count(*) FROM (SELECT prediction_id FROM conviction_votes
                                            GROUP BY prediction_id HAVING count(DISTINCT voice) >= 2)"""),
         "Independent voices that agree on what to forecast"),
        ("Predictions with 3+ voices", q("""SELECT count(*) FROM (SELECT prediction_id FROM conviction_votes
                                            GROUP BY prediction_id HAVING count(DISTINCT voice) >= 3)"""), ""),
    ]
    return pd.DataFrame(rows, columns=["Step", "Count", "What it means"])


def predictions(con):
    cats = config.TAXONOMY
    tags = pd.read_sql("SELECT prediction_id, tag_type, tag_value FROM tags", con)
    cat = (tags[tags.tag_type == "category"].assign(n=lambda d: d.tag_value.map(cats))
           .groupby("prediction_id").n.agg(lambda s: "; ".join(sorted(s))))
    typ = tags[tags.tag_type == "type"].groupby("prediction_id").tag_value.first()
    votes = pd.read_sql("""SELECT cv.prediction_id, cv.voice, cv.points, e.geography
                           FROM conviction_votes cv JOIN experts e ON e.expert_id = cv.voice""", con)
    v = votes.groupby("prediction_id").agg(
        voices=("voice", "nunique"), say_yes=("points", lambda s: int((s > 50).sum())),
        say_no=("points", lambda s: int((s < 50).sum())), even=("points", lambda s: int((s == 50).sum())),
        india_voice=("geography", lambda s: "yes" if (s == "India").any() else ""))
    stmts = pd.read_sql("""SELECT ps.prediction_id, count(*) statements, count(DISTINCT s.article_id) articles,
                                  min(a.published_at) first_seen, max(a.published_at) last_seen
                           FROM prediction_statements ps JOIN statements s USING (statement_id)
                           JOIN articles a USING (article_id) GROUP BY ps.prediction_id""", con)
    p = pd.read_sql("""SELECT p.prediction_id, p.canonical_outcome, p.horizon, p.deadline, c.d1, c.d1_rank_horizon,
                              p.resolution_test, p.watch
                       FROM predictions p LEFT JOIN conviction c USING (prediction_id)""", con)
    df = (p.merge(stmts, on="prediction_id", how="left").merge(v, on="prediction_id", how="left")
          .assign(category=lambda d: d.prediction_id.map(cat), type=lambda d: d.prediction_id.map(typ)))
    for c in ["voices", "say_yes", "say_no", "even"]:
        df[c] = df[c].fillna(0).astype(int)
    df["horizon"] = df.horizon.fillna("No deadline")
    df = df.sort_values(["voices", "d1"], ascending=[False, False])
    return df[["prediction_id", "canonical_outcome", "category", "type", "horizon", "deadline", "voices", "say_yes",
               "say_no", "even", "india_voice", "statements", "articles", "first_seen", "last_seen", "d1",
               "d1_rank_horizon", "resolution_test", "watch"]].rename(columns={
        "prediction_id": "ID", "canonical_outcome": "Prediction", "category": "Category", "type": "Type",
        "horizon": "Horizon", "deadline": "Deadline", "voices": "Voices counted", "say_yes": "Say yes",
        "say_no": "Say no", "even": "Even odds", "india_voice": "India voice", "statements": "Statements",
        "articles": "Articles", "first_seen": "First seen", "last_seen": "Last seen", "d1": "Conviction score",
        "d1_rank_horizon": "Rank in horizon", "resolution_test": "How to check it", "watch": "What to watch"})


def statements(con):
    df = pd.read_sql("""
        SELECT ps.prediction_id, s.statement_id, COALESCE(v.name, e.name) voice, e.type voice_type, e.geography,
               s.stance, s.stated_probability, s.deadline, s.paraphrase, s.excerpt, s.conditions,
               a.site, a.published_at, a.canonical_url, sa.category site_kind,
               CASE WHEN cv.statement_id IS NOT NULL THEN 'yes' ELSE 'no' END counted, cv.points, cv.weight
        FROM statements s JOIN prediction_statements ps USING (statement_id)
        JOIN experts e ON e.expert_id = s.expert_id
        LEFT JOIN experts v ON v.expert_id = s.voice_id
        JOIN articles a USING (article_id)
        LEFT JOIN site_authority sa ON sa.site = a.site
        LEFT JOIN conviction_votes cv ON cv.statement_id = s.statement_id AND cv.prediction_id = ps.prediction_id
        ORDER BY ps.prediction_id, a.published_at""", con)
    return df.rename(columns={
        "prediction_id": "Prediction ID", "statement_id": "Statement ID", "voice": "Voice", "voice_type": "Voice type",
        "geography": "Geography", "stance": "Stance", "stated_probability": "Stated probability",
        "deadline": "Deadline said", "paraphrase": "What they said", "excerpt": "Quote", "conditions": "Conditions",
        "site": "Site", "published_at": "Published", "canonical_url": "Link", "site_kind": "Site kind",
        "counted": "Counted in score", "points": "Points", "weight": "Weight"})


def voices(con):
    return pd.read_sql("""
        SELECT COALESCE(s.voice_id, s.expert_id) id, COALESCE(v.name, e.name) voice, COALESCE(v.type, e.type) type,
               COALESCE(v.kind, e.kind) kind, COALESCE(v.geography, e.geography) geography,
               count(*) statements, count(DISTINCT ps.prediction_id) predictions, count(DISTINCT s.article_id) articles
        FROM statements s JOIN experts e ON e.expert_id = s.expert_id LEFT JOIN experts v ON v.expert_id = s.voice_id
        JOIN prediction_statements ps USING (statement_id)
        GROUP BY 1 ORDER BY statements DESC""", con).rename(columns=str.capitalize)


README = [
    ("Vibe Trends 2027 · final dataset", ""),
    ("Run", config.RUN_ID),
    ("Sources published", f"{config.FROM} to {config.THROUGH}"),
    ("", ""),
    ("Funnel", "How many items survived each step, from searches to distinct predictions."),
    ("Predictions", "One row per distinct prediction. Sorted by how many independent voices made it. "
                    "Say yes / Say no / Even odds count those voices by stance. Use the filter row."),
    ("Statements", "One row per forecast found in an article: who said it, the quote and the link. "
                   "Filter by Prediction ID to see everyone behind one prediction. 'Counted in score' is no for "
                   "content-farm sites, repeat statements by the same voice and media outlets that only relay a forecaster."),
    ("Voices", "Each person or organisation with how many statements and predictions they made."),
    ("", ""),
    ("Conviction score", "50 = neutral. Each voice adds 90 for a firm yes, 75 for a hedged yes, 10 or 25 for a no, "
                         "or its stated probability. Voices with a good published track record weigh a little more."),
]


def build(con):
    out = config.RUN_DIR / OUT_NAME
    tabs = {"Funnel": funnel(con), "Predictions": predictions(con), "Statements": statements(con), "Voices": voices(con)}
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        pd.DataFrame(README, columns=["Tab", "Notes"]).to_excel(xw, sheet_name="Read me", index=False)
        for name, df in tabs.items():
            df.to_excel(xw, sheet_name=name, index=False)
        head = PatternFill("solid", fgColor="1F2937")
        widths = {"Prediction": 70, "What they said": 60, "Quote": 60, "How to check it": 60, "What to watch": 50,
                  "Notes": 110, "What it means": 70, "Link": 40, "Category": 30, "Step": 34, "Voice": 30}
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            if ws.max_row > 1:
                ws.auto_filter.ref = ws.dimensions
            for i, cell in enumerate(ws[1], 1):
                cell.font, cell.fill = Font(bold=True, color="FFFFFF"), head
                ws.column_dimensions[get_column_letter(i)].width = widths.get(cell.value, 14)
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="top", wrap_text=ws.column_dimensions[cell.column_letter].width >= 50)
    print(f"dataset: {out} ({out.stat().st_size // 1024} KB) " +
          ", ".join(f"{k} {len(v)}" for k, v in tabs.items()))
    return out
