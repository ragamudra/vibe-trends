"""Vibe Trends 2027 - Part 1 pipeline.

  python run.py all                      # every stage; safe to re-run, resumes where it stopped
  python run.py search --limit 5         # one stage, optionally limited
  python run.py status                   # counts and spend so far

Stages in order: plan search fetch extract voices cluster review tag rank strength history authority conviction dedupe conviction scope tests evidence matrix score coverage export workbook dataset site
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
from dotenv import load_dotenv

from vt import analyze, config, conviction, dataset, dataset_v3, db, extract_v3, site_v3, trend_features, trends, export, extract, features, score, search, site, workbook

STAGES = ["plan", "search", "fetch", "extract", "voices", "cluster", "review", "tag", "rank", "strength", "history",
          "authority", "conviction", "dedupe", "conviction", "scope", "tests", "evidence", "matrix", "score", "coverage", "export", "workbook",
          "dataset", "site",
          "trend_cluster", "trend_canon", "trend_conviction", "trend_evidence", "trend_score", "extract_v3", "site_v3", "trend_merge", "applied_prefetch", "dataset_v3", "trend_attach", "trend_lens", "cluster_score", "cluster_merge", "trend_detach", "trend_opposites"]


def status(con):
    q = lambda sql: con.execute(sql).fetchone()[0]
    print(f"run {config.RUN_ID}")
    done_q = q("SELECT count(*) FROM queries WHERE status='done'")
    print(f"  queries      {q('SELECT count(*) FROM queries')} (done {done_q})")
    print(f"  results      {q('SELECT count(*) FROM results')}")
    print(f"  articles     {q('SELECT count(*) FROM articles')}  fetched {q('SELECT count(*) FROM articles WHERE fetched_at IS NOT NULL')}")
    for r in con.execute("SELECT extract_status, count(*) FROM articles GROUP BY 1"):
        print(f"     extract {r[0]:<13} {r[1]}")
    print(f"  voices       {q('SELECT count(DISTINCT expert_id) FROM statements')}")
    print(f"  statements   {q('SELECT count(*) FROM statements')}   exclusions {q('SELECT count(*) FROM exclusions')}")
    print(f"  predictions  {q('SELECT count(*) FROM predictions')}")
    # Real progress: Claude responses received (saved even before the article's row is written).
    for r in con.execute("""SELECT stage, count(*), sum(stop_reason='end_turn'), max(substr(created_at, 12, 8)),
                            sum(cost_usd) FROM llm_calls GROUP BY stage ORDER BY min(created_at)"""):
        print(f"  claude {r[0]:<8} {r[2]} ok / {r[1]} calls, last at {r[3]} UTC, ₹{r[4] * config.USD_TO_INR:.1f}")
    usd = db.spent_usd(con)
    print(f"  spend        ${usd:.3f} = ₹{usd * config.USD_TO_INR:.1f} of ₹{config.BUDGET_INR:.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES + ["all", "status"])
    ap.add_argument("--sample", action="store_true", help="trend_canon: 20 clusters only")
    ap.add_argument("--limit", type=int, help="cap items for this stage (smoke tests)")
    a = ap.parse_args()
    load_dotenv(config.ENV_FILE)
    for k in ("ANTHROPIC_API_KEY", "TAVILY_API_KEY"):
        if not os.environ.get(k):
            sys.exit(f"{k} missing from {config.ENV_FILE}")
    con = db.connect()
    stages = STAGES if a.stage == "all" else [a.stage] if a.stage != "status" else []
    for s in stages:
        print(f"== {s} ==", flush=True)
        if s == "plan":
            print(f"added {search.plan(con)} queries")
        elif s == "search":
            print(f"ran {search.search(con, a.limit)} queries")
        elif s == "fetch":
            print(f"fetched {search.fetch(con, a.limit)} articles")
        elif s == "extract":
            print(f"extracted {extract.extract(con, a.limit)} articles")
        elif s == "voices":
            analyze.voices(con)
        elif s == "evidence":
            features.evidence(con)
        elif s == "history":
            features.history(con)
        elif s in ("strength", "conviction", "dedupe", "scope", "tests"):
            getattr(conviction, s)(con)
        elif s == "trend_cluster":
            trends.trend_cluster(con)
        elif s == "trend_canon":
            trends.trend_canon(con, trends.sample_ids(con) if a.sample else None)
        elif s == "trend_conviction":
            trends.trend_conviction(con)
        elif s == "trend_opposites":
            trends.trend_opposites(con)
        elif s == "trend_detach":
            trends.trend_detach(con)
        elif s == "cluster_merge":
            trends.cluster_merge(con)
        elif s == "cluster_score":
            trend_features.score_clusters(con)
        elif s == "trend_attach":
            trends.trend_attach(con)
        elif s == "trend_lens":
            trends.trend_lens(con)
        elif s == "dataset_v3":
            dataset_v3.build(con)
        elif s == "applied_prefetch":
            trend_features.applied_prefetch(con)
        elif s == "trend_merge":
            trends.trend_merge(con)
        elif s == "site_v3":
            site_v3.build(con)
        elif s == "extract_v3":
            extract_v3.run(con, a.limit)
        elif s == "trend_evidence":
            trend_features.evidence(con)
        elif s == "trend_score":
            trend_features.score(con)
        elif s == "dataset":
            dataset.build(con)
        elif s == "site":
            site.build(con)
        elif s == "authority":
            features.authority(con)
        elif s == "matrix":
            features.matrix(con)
        elif s == "score":
            score.score(con)
        elif s == "workbook":
            workbook.build(con, "full run")
        elif s == "cluster":
            analyze.cluster(con)
        elif s == "review":
            analyze.review(con)
        elif s == "tag":
            analyze.tag(con)
        elif s == "rank":
            analyze.rank(con)
        elif s == "coverage":
            analyze.coverage(con)
        elif s == "export":
            m = export.export(con)
            print(f"exported to {config.RUN_DIR / 'export'}; spend ₹{m['spend_inr']}")
    status(con)


if __name__ == "__main__":
    main()
