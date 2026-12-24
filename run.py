"""Vibe Trends 2027 - Part 1 pipeline.

  python run.py all                      # every stage; safe to re-run, resumes where it stopped
  python run.py search --limit 5         # one stage, optionally limited
  python run.py status                   # counts and spend so far

Stages in order: plan search fetch extract voices cluster review tag rank evidence history matrix coverage export
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
from dotenv import load_dotenv

from vt import analyze, config, db, export, extract, features, search

STAGES = ["plan", "search", "fetch", "extract", "voices", "cluster", "review", "tag", "rank", "evidence", "history",
          "matrix", "coverage", "export"]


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
    usd = db.spent_usd(con)
    print(f"  spend        ${usd:.3f} = ₹{usd * config.USD_TO_INR:.1f} of ₹{config.BUDGET_INR:.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES + ["all", "status"])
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
        elif s == "matrix":
            features.matrix(con)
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
