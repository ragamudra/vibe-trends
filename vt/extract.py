"""Stage: extract testable forecasts from each article (Claude Haiku), resolve speakers to expert IDs."""
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config, db, llm

STANCES = ["support", "oppose", "even", "below_half", "unclear"]
EXCLUSION_REASONS = ["company_target", "general_commentary", "unsupported_possibility", "no_testable_outcome",
                     "outside_horizon", "unattributed", "other"]

SCHEMA = llm.obj({
    "is_forecast_source": {"type": "boolean"},
    "published_date": {"type": "string", "description": "YYYY-MM-DD if the text states it, else empty"},
    "predictions": {"type": "array", "items": llm.obj({
        "speaker": {"type": "string", "description": "Person or institution making the forecast"},
        "speaker_type": {"type": "string", "enum": ["individual", "institution"]},
        "speaker_affiliation": {"type": "string"},
        "speaker_geography": {"type": "string", "enum": ["India", "Global"]},
        "paraphrase": {"type": "string", "description": "Short paraphrase of what they said"},
        "excerpt": {"type": "string", "description": "Verbatim supporting excerpt, at most 40 words"},
        "outcome": {"type": "string", "description": "Stance-neutral, testable outcome, e.g. 'An AI system wins an IMO gold medal'"},
        "scope": {"type": "string", "description": "Who/where/what the outcome covers; empty if general"},
        "conditions": {"type": "string", "description": "Stated conditions or qualifiers; empty if none"},
        "deadline": {"type": "string", "description": "YYYY, YYYY-MM or YYYY-MM-DD; empty if none stated"},
        "deadline_basis": {"type": "string", "enum": ["explicit", "relative_to_publication", "none"]},
        "stance": {"type": "string", "enum": STANCES},
        "stated_probability": {"type": "string", "description": "As stated, e.g. '70%' or 'likely'; empty if none"},
        "probability_scope": {"type": "string", "description": "What the probability applies to, if joint or conditional"},
        "locator": {"type": "string", "description": "Where in the source: heading, item number or first words of the paragraph"},
    })},
    "exclusions": {"type": "array", "items": llm.obj({
        "text": {"type": "string", "description": "Short description of the excluded statement"},
        "reason": {"type": "string", "enum": EXCLUSION_REASONS},
    })},
})

PROMPT = """Extract AI forecasts from this source for the Vibe Trends 2027 study.

Study window: sources published {from_} to {through}. Horizons: short term 2027, long term 2028-2030.

Rules:
1. Include a prediction only if a named person or institution states that a specific, testable AI-related outcome
   will (or will not) happen. The outcome must be resolvable later as true or false.
2. Write `outcome` stance-neutral: describe the event itself. Put the speaker's view in `stance`:
   support = expects it; oppose = expects it NOT to happen; even = about 50/50; below_half = gives under 50%;
   unclear = cannot tell. Two people disagreeing about the same event must produce the same `outcome` text pattern.
3. Split compound statements when the parts can resolve independently. Keep joint probabilities joint.
4. Deadline: use what the speaker says ("by 2028", "in 2027"). "Next year" in a 2026 source = the next calendar year,
   with deadline_basis relative_to_publication. NEVER derive a deadline only from the publication date. If no
   timing is stated, leave it empty with basis none.
5. Exclude (list in `exclusions`, not `predictions`): a company announcing its own product plans or targets,
   general commentary or opinions without a testable outcome, vague "could"/"might" possibilities, and forecasts
   whose deadline is after 2030 or already passed.
6. Attribute to the actual speaker. If the article's author makes the forecast, the speaker is the author (or the
   publication if no author is named). Use a person's full name, or an organisation's short standard name
   (e.g. "AI Futures Project", "Gartner"), with no member lists, roles or descriptions in `speaker`.
7. If the source contains no forecasts, return is_forecast_source false and empty arrays.

Source URL: {url}
Title: {title}
Publication date (metadata, may be missing or wrong): {date}

<source>
{text}
</source>"""

FORECAST_RE = re.compile(config.FORECAST_PATTERN, re.I)


def _norm(name):
    return re.sub(r"^(dr|prof) ", "", re.sub(r"[^a-z0-9 ]", "", name.lower()).strip())


def expert_id(con, name, typ, affiliation, geography):
    key = _norm(name)
    row = con.execute("SELECT expert_id FROM experts WHERE name_key=?", (key,)).fetchone()
    if row:
        return row[0]
    eid = db.next_id(con, "experts", "expert_id", "E", 4)
    con.execute("INSERT INTO experts (expert_id, name, name_key, type, affiliation, geography) VALUES (?,?,?,?,?,?)",
                (eid, name, key, typ, affiliation, geography))
    return eid


def extract(con, limit=None):
    rows = con.execute("""SELECT * FROM articles WHERE extract_status='pending' AND fetched_at IS NOT NULL
                          ORDER BY article_id""").fetchall()
    todo = []
    for a in rows:
        if any(a["site"] == b or a["site"].endswith("." + b) for b in config.BLOCKED_SITES):
            note = "blocked site (encyclopedia or aggregator)"
        elif not a["text"]:
            note = "no accessible text (" + (a["access_status"] or "?") + ")"
        elif a["in_window"] == "no":
            note = f"published {a['published_at']} outside window"
        elif not FORECAST_RE.search(a["text"]):
            note = "no horizon year or forecast language (free pre-filter)"
        else:
            todo.append(a)
            continue
        con.execute("UPDATE articles SET extract_status='skipped', extract_note=? WHERE article_id=?",
                    (note, a["article_id"]))
    con.commit()
    if limit:
        todo = todo[: int(limit)]

    def run(a):
        prompt = PROMPT.format(from_=config.FROM, through=config.THROUGH, url=a["canonical_url"],
                               title=a["title"] or "", date=a["published_at"] or "unknown", text=a["text"])
        return llm.call_json(con, "extract", a["article_id"], prompt, SCHEMA)

    done = 0
    with ThreadPoolExecutor(config.LLM_WORKERS) as ex:
        futures = {ex.submit(run, a): a for a in todo}
        for fut in as_completed(futures):  # store each article as soon as its reply arrives
            a = futures[fut]
            try:
                data, note = fut.result()
            except llm.BudgetExceeded as e:
                print("STOP:", e)
                for f in futures:
                    f.cancel()
                break
            except Exception as e:
                con.execute("UPDATE articles SET extract_status='failed', extract_note=? WHERE article_id=?",
                            (str(e)[:300], a["article_id"]))
                continue
            if data is None:
                con.execute("UPDATE articles SET extract_status='failed', extract_note=? WHERE article_id=?",
                            (note, a["article_id"]))
                continue
            _store(con, a, data)
            done += 1
            con.commit()
    con.commit()
    return done


def _store(con, a, data):
    aid = a["article_id"]
    # Source date: page metadata wins; the date printed in the text fills a gap (spec: source date overrides filter).
    if not a["published_at"] and data["published_date"][:10]:
        d = data["published_date"][:10]
        in_window = "yes" if config.FROM <= d <= config.THROUGH else "no"
        con.execute("UPDATE articles SET published_at=?, date_source='text', in_window=? WHERE article_id=?",
                    (d, in_window, aid))
        if in_window == "no":
            con.execute("UPDATE articles SET extract_status='skipped', extract_note=? WHERE article_id=?",
                        (f"published {d} outside window (date found in text)", aid))
            return
    for p in data["predictions"]:
        eid = expert_id(con, p["speaker"], p["speaker_type"], p["speaker_affiliation"], p["speaker_geography"])
        if con.execute("SELECT 1 FROM statements WHERE article_id=? AND speaker_raw=? AND outcome=?",
                       (aid, p["speaker"], p["outcome"])).fetchone():
            continue
        sid = db.next_id(con, "statements", "statement_id", "S", 5)
        con.execute("""INSERT INTO statements (statement_id, article_id, expert_id, speaker_raw, paraphrase, excerpt,
                       outcome, scope, conditions, deadline, deadline_basis, stance, stated_probability,
                       probability_scope, locator) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (sid, aid, eid, p["speaker"], p["paraphrase"], p["excerpt"], p["outcome"], p["scope"],
                     p["conditions"], p["deadline"], p["deadline_basis"], p["stance"], p["stated_probability"],
                     p["probability_scope"], p["locator"]))
    for x in data["exclusions"]:
        xid = db.next_id(con, "exclusions", "exclusion_id", "X", 5)
        con.execute("INSERT INTO exclusions VALUES (?,?,?,?,?)", (xid, "article", aid, x["text"], x["reason"]))
    status = "done" if data["is_forecast_source"] or data["predictions"] else "no_forecasts"
    con.execute("UPDATE articles SET extract_status=?, extract_note=NULL WHERE article_id=?", (status, aid))
