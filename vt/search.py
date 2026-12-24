"""Stages: plan queries, search (Tavily), and fetch article text (Trafilatura). No Claude calls here."""
import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
import trafilatura

from . import config, db

TRACKING = re.compile(r"^(utm_|fbclid|gclid|mc_|ref$|ref_src|cmpid|ocid|igshid|si$|s$|share)", re.I)
UA = {"user-agent": "Mozilla/5.0 (Macintosh) VibeTrendsResearch/2.0 (non-commercial research)"}


def canonical(url):
    """Lower-case host, drop www, fragment, trailing slash and tracking parameters; keep meaningful parameters."""
    p = urlsplit(url.strip())
    host = p.netloc.lower().removeprefix("www.").removeprefix("m.")
    q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if not TRACKING.match(k)]
    path = p.path.rstrip("/") or "/"
    return urlunsplit(("https", host, path, urlencode(q), ""))


def plan(con):
    """Insert broad and expert queries. Existing queries are kept (UNIQUE on text)."""
    rows = [("Broad", q) for q in config.BROAD_QUERIES]
    for group, names in config.EXPERTS.items():
        for n in names:
            rows.append(("Expert" if group != "Institution" else "Institution", f"{n} AI predictions 2027 2028"))
    added = 0
    for route, text in rows:
        if not con.execute("SELECT 1 FROM queries WHERE query_text=?", (text,)).fetchone():
            qid = db.next_id(con, "queries", "query_id", "Q", 4)
            con.execute("INSERT INTO queries (query_id, route, query_text, provider) VALUES (?,?,?, 'tavily')",
                        (qid, route, text))
            added += 1
    con.commit()
    return added


def _tavily(query):
    r = httpx.post("https://api.tavily.com/search", timeout=60, headers={
        "authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"}, json={
        "query": query, "search_depth": "basic", "max_results": config.TAVILY_MAX_RESULTS,
        "start_date": config.FROM, "end_date": config.THROUGH, "include_raw_content": "markdown"})
    r.raise_for_status()
    return r.json().get("results", [])


def search(con, limit=None):
    pending = con.execute("SELECT query_id, query_text FROM queries WHERE status != 'done' ORDER BY query_id"
                          + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
    with ThreadPoolExecutor(4) as ex:
        futures = {q["query_id"]: ex.submit(_tavily, q["query_text"]) for q in pending}
        for qid, fut in futures.items():
            try:
                results = fut.result()
            except Exception as e:  # logged, retried on the next run
                con.execute("UPDATE queries SET status='failed', error=?, ran_at=? WHERE query_id=?",
                            (str(e)[:300], db.now(), qid))
                continue
            for rank, r in enumerate(results, 1):
                rid = db.next_id(con, "results", "result_id", "R", 5)
                con.execute("""INSERT OR IGNORE INTO results (result_id, query_id, raw_url, canonical_url, rank, title,
                               snippet, provider_date, raw_content) VALUES (?,?,?,?,?,?,?,?,?)""",
                            (rid, qid, r["url"], canonical(r["url"]), rank, r.get("title"), r.get("content"),
                             r.get("published_date"), (r.get("raw_content") or "")[: config.MAX_ARTICLE_CHARS * 2]))
            con.execute("UPDATE queries SET status='done', n_results=?, error=NULL, ran_at=? WHERE query_id=?",
                        (len(results), db.now(), qid))
            con.commit()
    _dedupe(con)
    return len(pending)


def _dedupe(con):
    """One article per canonical URL; every search hit stays in `results`."""
    for r in con.execute("SELECT result_id, canonical_url, title FROM results WHERE article_id IS NULL").fetchall():
        row = con.execute("SELECT article_id FROM articles WHERE canonical_url=?", (r["canonical_url"],)).fetchone()
        if row:
            aid = row[0]
        else:
            aid = db.next_id(con, "articles", "article_id", "A", 4)
            con.execute("INSERT INTO articles (article_id, canonical_url, title, site) VALUES (?,?,?,?)",
                        (aid, r["canonical_url"], r["title"], urlsplit(r["canonical_url"]).netloc))
        con.execute("UPDATE results SET article_id=? WHERE result_id=?", (aid, r["result_id"]))
    con.commit()


def _fetch(url):
    try:
        resp = httpx.get(url, headers=UA, timeout=25, follow_redirects=True)
        if resp.status_code != 200:
            return {"status": f"http_{resp.status_code}"}
        doc = trafilatura.bare_extraction(resp.text, url=str(resp.url), with_metadata=True)
        if not doc or not getattr(doc, "text", None):
            return {"status": "no_text"}
        return {"status": "ok", "text": doc.text, "date": doc.date, "title": doc.title}
    except Exception as e:
        return {"status": "error:" + type(e).__name__}


def fetch(con, limit=None):
    """Fetch article text. Falls back to the search provider's copy when the site blocks or fails."""
    todo = con.execute("SELECT article_id, canonical_url FROM articles WHERE fetched_at IS NULL ORDER BY article_id"
                       + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
    with ThreadPoolExecutor(config.FETCH_WORKERS) as ex:
        for a, got in zip(todo, ex.map(lambda a: _fetch(a["canonical_url"]), todo)):
            hit = con.execute("""SELECT raw_url, raw_content, provider_date FROM results WHERE article_id=?
                                 ORDER BY length(raw_content) DESC LIMIT 1""", (a["article_id"],)).fetchone()
            text, source, date, date_source = None, None, None, None
            if got["status"] == "ok":
                text, source = got["text"], "page"
                date, date_source = got.get("date"), "page_metadata" if got.get("date") else None
            elif hit and hit["raw_content"]:
                text, source = hit["raw_content"], "search_provider_copy"
            if not date and hit and hit["provider_date"]:
                date, date_source = hit["provider_date"][:10], "search_provider"
            date = (date or "")[:10] or None
            in_window = "unknown" if not date else ("yes" if config.FROM <= date <= config.THROUGH else "no")
            truncated = int(bool(text) and len(text) > config.MAX_ARTICLE_CHARS)
            text = text[: config.MAX_ARTICLE_CHARS] if text else None
            con.execute("""UPDATE articles SET published_at=?, date_source=?, in_window=?, access_status=?,
                           text_source=?, content_hash=?, text=?, truncated=?, fetched_at=? WHERE article_id=?""",
                        (date, date_source, in_window, got["status"], source,
                         hashlib.sha256(text.encode()).hexdigest()[:16] if text else None, text, truncated,
                         db.now(), a["article_id"]))
    _dedupe_content(con)
    con.commit()
    return len(todo)


def _dedupe_content(con):
    """Identical text at two URLs (syndication) -> keep the first article, skip the copy."""
    seen = {}
    for a in con.execute("SELECT article_id, content_hash FROM articles WHERE content_hash IS NOT NULL ORDER BY article_id"):
        if a["content_hash"] in seen:
            con.execute("UPDATE articles SET extract_status='skipped', extract_note=? WHERE article_id=? AND extract_status='pending'",
                        (f"duplicate content of {seen[a['content_hash']]}", a["article_id"]))
        else:
            seen[a["content_hash"]] = a["article_id"]
