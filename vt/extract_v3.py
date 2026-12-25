"""V3 extraction (2026-12-25): relaxed rules and a technology scope, run over the same articles.

Changes from V2, agreed with the user:
- Trend claims count even without a testable outcome ("X becomes the norm / the main approach / the hot area").
- Kept with a penalty (vote weight 0.5 later): forecasts beyond 2030 or "takes years", and unnamed speakers.
- Still excluded: vague possibilities ("could", "might"), a company's own product targets, advice, and anything
  outside the technology scope (stock markets, market size / TAM, chip market shares, data-centre construction
  and power, GDP and economic growth, jobs).
- No forecast-word pre-filter. Content-farm sites are not read (they never vote).
"""
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config, db, extract, llm

STAGE = "extract_v3"
EXCLUSION_REASONS = ["vague_possibility", "company_target", "advice", "out_of_scope", "no_ai_claim",
                     "not_forward_looking", "too_generic", "other"]

SCHEMA = llm.obj({
    "predictions": {"type": "array", "items": llm.obj({
        "speaker": {"type": "string", "description": "Person or institution; 'Unnamed' if the source gives none"},
        "speaker_type": {"type": "string", "enum": ["individual", "institution", "unnamed"]},
        "speaker_affiliation": {"type": "string"},
        "speaker_geography": {"type": "string", "enum": ["India", "Global"]},
        "claim_kind": {"type": "string", "enum": ["forecast", "trend_claim"],
                       "description": "forecast = a specific outcome; trend_claim = a direction or shift without a test"},
        "paraphrase": {"type": "string", "description": "Short paraphrase of what they said"},
        "excerpt": {"type": "string", "description": "Verbatim supporting excerpt, at most 40 words"},
        "outcome": {"type": "string", "description": "Stance-neutral outcome or shift, e.g. 'Small language models become the default for enterprise AI work'"},
        "conditions": {"type": "string", "description": "Stated conditions or qualifiers; empty if none"},
        "deadline": {"type": "string", "description": "YYYY, YYYY-MM, 'next year' resolved to YYYY, 'after 2030', or empty"},
        "deadline_basis": {"type": "string", "enum": ["explicit", "relative_to_publication", "beyond_2030", "none"]},
        "stance": {"type": "string", "enum": extract.STANCES},
        "stated_probability": {"type": "string", "description": "As stated, e.g. '70%'; empty if none"},
    })},
    "exclusions": {"type": "array", "items": llm.obj({
        "speaker": {"type": "string"},
        "text": {"type": "string", "description": "Short description of the excluded statement"},
        "reason": {"type": "string", "enum": EXCLUSION_REASONS},
    })},
})

PROMPT = """Extract views on where AI technology is heading from this source, for "Vibe Trends", an article that
collects everyone's year-end AI predictions and shows the trends behind them.

Source published: {date}. We care most about 2027-2030, but keep later horizons too.

SCOPE: what AI can do and how it is built and used:
- models and approaches (small or large models, open-weight, local or on-prem, new architectures, world models,
  reasoning, training methods, efficiency)
- capabilities (AGI, superintelligence, agents, voice, video, multimodal, coding, robotics and physical AI)
- how AI is deployed and used (enterprise adoption patterns, interfaces, devices, sovereign AI)
- AI compute and chip shortages, the AI bubble and AI funding, AI regulation, policy and safety
- AI's effect on jobs and hiring
OUT OF SCOPE (exclude with reason out_of_scope): stock markets and indices, market size / TAM / revenue figures,
chip or memory market shares, data-centre construction, power and electricity, GDP and economic growth.

Include (in `predictions`):
1. Forecasts: a named voice says a specific outcome will (or will not) happen.
2. Trend claims: a voice says something WILL become the norm, the default, the main approach, mainstream, the hot
   area, or that the field WILL shift from A to B, even without a testable outcome. It must point to the future
   with a time anchor: a year, "next year", "in the coming years", or the source is a year-ahead predictions piece
   (then use the following year, basis relative_to_publication). A description of what is already happening is
   not a prediction (exclude as not_forward_looking).
3. Long horizons ("after 2030", "takes years, not months") with deadline_basis beyond_2030.
4. Unnamed views ("experts say", "analysts expect", an unsigned report): speaker "Unnamed", speaker_type unnamed.
Write `outcome` stance-neutral and in plain words; put the voice's view in `stance` (support = expects it; oppose =
expects it not to happen; even = about 50/50; below_half = under 50%; unclear). One item per distinct claim.
Attribute to the actual speaker: a person's full name or an organisation's short name, no roles or lists.

Exclude (list in `exclusions`): vague possibilities ("could", "might", "may" with no expectation), a company
announcing its own product plans or targets, advice ("you should watch X"), out-of-scope topics, statements with
no AI claim, descriptions of the present (not_forward_looking), and claims too generic to watch for, such as "AI
transforms industries" or "India becomes a centre for AI innovation" (too_generic).

Source URL: {url}
Title: {title}

<source>
{text}
</source>"""


def run(con, limit=None, seed=7):
    todo = con.execute("SELECT * FROM articles WHERE v3_status='pending' ORDER BY article_id").fetchall()
    if limit:
        todo = random.Random(seed).sample(list(todo), min(int(limit), len(todo)))

    def call(a):
        prompt = PROMPT.format(date=a["published_at"] or "unknown", url=a["canonical_url"], title=a["title"] or "",
                               text=a["text"][:config.MAX_ARTICLE_CHARS])
        return llm.call_json(con, STAGE, a["article_id"], prompt, SCHEMA)

    done = 0
    with ThreadPoolExecutor(config.LLM_WORKERS) as ex:
        futs = {ex.submit(call, a): a for a in todo}
        for f in as_completed(futs):
            a = futs[f]
            try:
                data, note = f.result()
            except llm.BudgetExceeded as e:
                print("STOP:", e)
                break
            except Exception as e:
                con.execute("UPDATE articles SET v3_status='failed' WHERE article_id=?", (a["article_id"],))
                print("  failed", a["article_id"], str(e)[:100])
                continue
            if data is None:
                con.execute("UPDATE articles SET v3_status='failed' WHERE article_id=?", (a["article_id"],))
                continue
            _store(con, a, data)
            done += 1
            con.commit()
    con.commit()
    print(f"extract_v3: {done} articles read; statements {con.execute('SELECT count(*) FROM statements').fetchone()[0]}, "
          f"exclusions {con.execute('SELECT count(*) FROM exclusions').fetchone()[0]}")


def _store(con, a, data):
    aid = a["article_id"]
    for p in data["predictions"]:
        name = p["speaker"] if p["speaker_type"] != "unnamed" else f"Unnamed · {a['site']}"
        eid = extract.expert_id(con, name, "institution" if p["speaker_type"] == "unnamed" else p["speaker_type"],
                                p["speaker_affiliation"], p["speaker_geography"])
        if p["speaker_type"] == "unnamed":
            con.execute("UPDATE experts SET kind='unnamed' WHERE expert_id=?", (eid,))
        sid = db.next_id(con, "statements", "statement_id", "S", 5)
        con.execute("""INSERT OR IGNORE INTO statements (statement_id, article_id, expert_id, speaker_raw, paraphrase, excerpt,
                       outcome, scope, conditions, deadline, deadline_basis, stance, stated_probability,
                       probability_scope, locator) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (sid, aid, eid, p["speaker"], p["paraphrase"], p["excerpt"], p["outcome"], p["claim_kind"],
                     p["conditions"], p["deadline"], p["deadline_basis"], p["stance"], p["stated_probability"], "", ""))
    for x in data["exclusions"]:
        xid = db.next_id(con, "exclusions", "exclusion_id", "X", 5)
        con.execute("INSERT INTO exclusions VALUES (?,?,?,?,?)",
                    (xid, "article", aid, (x["speaker"] + ": " if x["speaker"] else "") + x["text"], x["reason"]))
    con.execute("UPDATE articles SET v3_status=? WHERE article_id=?",
                ("done" if data["predictions"] else "no_claims", aid))
