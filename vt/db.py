"""SQLite store. Every stage reads and writes here, so a stopped run resumes where it left off."""
import sqlite3
from datetime import datetime, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
  query_id TEXT PRIMARY KEY, route TEXT, query_text TEXT UNIQUE, provider TEXT,
  status TEXT DEFAULT 'pending', n_results INTEGER, error TEXT, ran_at TEXT);
CREATE TABLE IF NOT EXISTS results (
  result_id TEXT PRIMARY KEY, query_id TEXT REFERENCES queries, raw_url TEXT, canonical_url TEXT,
  rank INTEGER, title TEXT, snippet TEXT, provider_date TEXT, raw_content TEXT,
  screening_status TEXT, screening_reason TEXT, article_id TEXT,
  UNIQUE (query_id, raw_url));
CREATE TABLE IF NOT EXISTS articles (
  article_id TEXT PRIMARY KEY, canonical_url TEXT UNIQUE, title TEXT, site TEXT,
  published_at TEXT, date_source TEXT, in_window TEXT, access_status TEXT, text_source TEXT,
  content_hash TEXT, text TEXT, truncated INTEGER DEFAULT 0, fetched_at TEXT,
  extract_status TEXT DEFAULT 'pending', extract_note TEXT);
CREATE TABLE IF NOT EXISTS experts (
  expert_id TEXT PRIMARY KEY, name TEXT, name_key TEXT UNIQUE, type TEXT, affiliation TEXT,
  geography TEXT, queried INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS statements (
  statement_id TEXT PRIMARY KEY, article_id TEXT REFERENCES articles, expert_id TEXT REFERENCES experts,
  speaker_raw TEXT, paraphrase TEXT, excerpt TEXT, outcome TEXT, scope TEXT, conditions TEXT,
  deadline TEXT, deadline_basis TEXT, stance TEXT, stated_probability TEXT, probability_scope TEXT,
  locator TEXT, UNIQUE (article_id, speaker_raw, outcome));
CREATE TABLE IF NOT EXISTS exclusions (
  exclusion_id TEXT PRIMARY KEY, source_type TEXT, source_id TEXT, text TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS clusters (
  cluster_id TEXT PRIMARY KEY, size INTEGER, cohesion REAL, model TEXT, threshold REAL, linkage TEXT);
CREATE TABLE IF NOT EXISTS cluster_members (cluster_id TEXT, statement_id TEXT, PRIMARY KEY (cluster_id, statement_id));
CREATE TABLE IF NOT EXISTS linkage (step_id INTEGER PRIMARY KEY, left_id TEXT, right_id TEXT, distance REAL, size INTEGER);
CREATE TABLE IF NOT EXISTS reviews (
  review_id TEXT PRIMARY KEY, cluster_id TEXT, input_ids TEXT, output_ids TEXT, action TEXT, reason TEXT, reviewer TEXT);
CREATE TABLE IF NOT EXISTS predictions (
  prediction_id TEXT PRIMARY KEY, cluster_id TEXT, canonical_outcome TEXT, deadline TEXT,
  resolution_test TEXT, horizon TEXT, timing_flag TEXT, evidence_query TEXT, review_flag TEXT);
CREATE TABLE IF NOT EXISTS prediction_statements (prediction_id TEXT, statement_id TEXT, PRIMARY KEY (prediction_id, statement_id));
CREATE TABLE IF NOT EXISTS tags (prediction_id TEXT, tag_type TEXT, tag_value TEXT, PRIMARY KEY (prediction_id, tag_type, tag_value));
CREATE TABLE IF NOT EXISTS votes (
  prediction_id TEXT, expert_id TEXT, stance TEXT, statement_ids TEXT, flag TEXT,
  PRIMARY KEY (prediction_id, expert_id));
CREATE TABLE IF NOT EXISTS ranks (
  entity_type TEXT, entity_id TEXT, view TEXT, rank INTEGER, support INTEGER, oppose INTEGER,
  PRIMARY KEY (entity_type, entity_id, view));
CREATE TABLE IF NOT EXISTS coverage (topic TEXT PRIMARY KEY, status TEXT, best_similarity REAL, prediction_ids TEXT);
CREATE TABLE IF NOT EXISTS llm_calls (
  cache_key TEXT PRIMARY KEY, stage TEXT, item_id TEXT, model TEXT, input_tokens INTEGER,
  output_tokens INTEGER, cost_usd REAL, stop_reason TEXT, response TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS limitations (id INTEGER PRIMARY KEY AUTOINCREMENT, stage TEXT, description TEXT);
CREATE TABLE IF NOT EXISTS params (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS site_authority (site TEXT PRIMARY KEY, category TEXT, authority REAL, rationale TEXT);
CREATE TABLE IF NOT EXISTS http_cache (key TEXT PRIMARY KEY, status INTEGER, body TEXT, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS feature_evidence (
  evidence_id TEXT PRIMARY KEY, prediction_id TEXT, source TEXT, metric TEXT, value REAL, unit TEXT,
  period_start TEXT, period_end TEXT, geography TEXT, source_url TEXT, detail TEXT, retrieved_at TEXT,
  query TEXT, relevance TEXT, method TEXT, missing_reason TEXT);
CREATE TABLE IF NOT EXISTS history (
  history_id TEXT PRIMARY KEY, expert_id TEXT, forecast TEXT, made_on TEXT, deadline TEXT, original_url TEXT,
  outcome TEXT, outcome_url TEXT, grade TEXT, basis TEXT, rationale TEXT, reviewer TEXT);
CREATE TABLE IF NOT EXISTS accuracy (
  expert_id TEXT, basis TEXT, correct INTEGER, partial INTEGER, incorrect INTEGER, unresolved INTEGER,
  denominator INTEGER, accuracy REAL, PRIMARY KEY (expert_id, basis));
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect():
    config.RUN_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH, check_same_thread=False, timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    for table, col in (("experts", "merged_into TEXT"), ("statements", "voice_id TEXT"),
                       ("predictions", "wikipedia_article TEXT"), ("predictions", "watch TEXT"), ("experts", "kind TEXT")):
        if col.split()[0] not in [r[1] for r in con.execute(f"PRAGMA table_info({table})")]:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
    return con


def next_id(con, table, col, prefix, width):
    """Sequential IDs (Q0001, A0001 ...). Natural-key UNIQUE constraints keep reruns from duplicating rows."""
    row = con.execute(f"SELECT {col} FROM {table} WHERE {col} LIKE ? ORDER BY {col} DESC LIMIT 1",
                      (prefix + "%",)).fetchone()
    n = int(row[0][len(prefix):]) + 1 if row else 1
    return f"{prefix}{n:0{width}d}"


def limitation(con, stage, text):
    if not con.execute("SELECT 1 FROM limitations WHERE stage=? AND description=?", (stage, text)).fetchone():
        con.execute("INSERT INTO limitations (stage, description) VALUES (?, ?)", (stage, text))


def spent_usd(con):
    return con.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM llm_calls").fetchone()[0]
