"""Stages: cluster (local embeddings), review (Claude), tag (Claude), votes + rank, coverage audit."""
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from . import config, db, llm

_model = None


def embedder():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model


def embed(texts):
    return embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def _text(s):
    # Outcome + scope only. Stance is kept out so opposing views of one outcome can match (spec §6).
    return s["outcome"] + (f" (scope: {s['scope']})" if s["scope"] else "")


# ---- Voice resolution ------------------------------------------------------------------------------
VOICE_SCHEMA = llm.obj({"groups": {"type": "array", "items": llm.obj({
    "canonical_name": {"type": "string"},
    "expert_ids": {"type": "array", "items": {"type": "string"}},
})}})

VOICE_PROMPT = """Below are speaker names extracted from AI forecast articles. Some refer to the same person or
organisation under different spellings, with or without titles, or with member lists
(e.g. "AI 2027 project" and "AI Futures Project (Daniel Kokotajlo, ...)" are one voice).
Return ONLY groups of two or more IDs that are certainly the same voice. A person and the organisation they
work for are DIFFERENT voices. When unsure, do not group.

{rows}"""


def voices(con, chunk=400):
    """Merge aliases into one voice so repeated names never add votes. Raw attribution stays in expert_id."""
    con.execute("UPDATE experts SET merged_into=NULL")
    experts = con.execute("SELECT expert_id, name, type, affiliation FROM experts ORDER BY name_key").fetchall()
    valid = {e["expert_id"] for e in experts}
    merged = 0
    for i in range(0, len(experts), chunk):
        part = experts[i:i + chunk]
        rows = "\n".join(f"- {e['expert_id']}: {e['name']} ({e['type']}; {e['affiliation'] or '-'})" for e in part)
        data, _ = llm.call_json(con, "voices", part[0]["expert_id"], VOICE_PROMPT.format(rows=rows), VOICE_SCHEMA)
        for g in (data or {}).get("groups", []):
            ids = sorted(dict.fromkeys(x for x in g["expert_ids"] if x in valid))
            for x in ids[1:]:
                con.execute("UPDATE experts SET merged_into=? WHERE expert_id=?", (ids[0], x))
                merged += 1
    merged += _deterministic_aliases(con)
    _classify_institutions(con)
    con.execute("""UPDATE statements SET voice_id = COALESCE(
                     (SELECT merged_into FROM experts e WHERE e.expert_id = statements.expert_id), expert_id)""")
    con.commit()
    print(f"{len(experts)} speaker names -> {len(experts) - merged} distinct voices")


def _root(con, eid):
    seen = set()
    while True:
        r = con.execute("SELECT merged_into FROM experts WHERE expert_id=?", (eid,)).fetchone()
        if not r or not r[0] or r[0] in seen:
            return eid
        seen.add(eid)
        eid = r[0]


def _deterministic_aliases(con):
    """Merges Haiku can miss: equal names after normalising, same surname with a short first name
    (Matt / Matthew Oostveen), and the configured alias list."""
    strip = lambda n: re.sub(r"\b(the|inc|ltd|research|report|group|labs?)\b", "", re.sub(r"[^a-z0-9 ]", " ", n.lower())).split()
    ex = con.execute("SELECT expert_id, name, type FROM experts ORDER BY expert_id").fetchall()
    by_key, n = {}, 0

    def merge(a, b):
        nonlocal n
        ra, rb = _root(con, a), _root(con, b)
        if ra != rb:
            con.execute("UPDATE experts SET merged_into=? WHERE expert_id=?", (ra, rb))
            n += 1
    for e in ex:
        key = " ".join(strip(e["name"]))
        if key and key in by_key:
            merge(by_key[key], e["expert_id"])
        by_key.setdefault(key, e["expert_id"])
    people = [(e["expert_id"], strip(e["name"])) for e in ex if e["type"] == "individual"]
    by_last = {}
    for eid, parts in people:
        if len(parts) >= 2:
            by_last.setdefault(parts[-1], []).append((eid, parts[0]))
    for group in by_last.values():
        for i, (a, fa) in enumerate(group):
            for b, fb in group[i + 1:]:
                if len(fa) >= 3 and len(fb) >= 3 and (fa.startswith(fb) or fb.startswith(fa)):
                    merge(a, b)
    names = {e["name"].lower(): e["expert_id"] for e in ex}
    for alias, target in config.VOICE_ALIASES.items():
        if alias.lower() in names and target.lower() in names:
            merge(names[target.lower()], names[alias.lower()])
    # flatten chains so merged_into always points at the root
    for e in ex:
        r = _root(con, e["expert_id"])
        if r != e["expert_id"]:
            con.execute("UPDATE experts SET merged_into=? WHERE expert_id=?", (r, e["expert_id"]))
    return n


KIND_SCHEMA = llm.obj({"items": {"type": "array", "items": llm.obj({
    "expert_id": {"type": "string"},
    "kind": {"type": "string", "enum": ["media_outlet", "company", "research_body", "analyst_firm", "government", "other"]},
})}})


def _classify_institutions(con, batch=80):
    todo = con.execute("SELECT expert_id, name, affiliation FROM experts WHERE type='institution' AND kind IS NULL").fetchall()
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        rows = "\n".join(f"- {e['expert_id']}: {e['name']} ({e['affiliation'] or '-'})" for e in part)
        data, _ = llm.call_json(con, "voicekind", part[0]["expert_id"],
                                "Classify each organisation: media_outlet (news site, magazine, newsletter or blog that "
                                "reports on others), company, research_body (university, lab, think tank), analyst_firm, "
                                "government, or other.\n\n" + rows, KIND_SCHEMA)
        valid = {e["expert_id"] for e in part}
        for it in (data or {}).get("items", []):
            if it["expert_id"] in valid:
                con.execute("UPDATE experts SET kind=? WHERE expert_id=?", (it["kind"], it["expert_id"]))
    con.commit()


# ---- Clustering ------------------------------------------------------------------------------------
def cluster(con):
    stmts = con.execute("SELECT statement_id, outcome, scope FROM statements ORDER BY statement_id").fetchall()
    if len(stmts) < 2:
        print("Not enough statements to cluster")
        return
    X = embed([_text(s) for s in stmts])
    ids = [s["statement_id"] for s in stmts]

    sens = []
    for t in config.SENSITIVITY_THRESHOLDS:
        lab = _fit(X, t).labels_
        sizes = np.bincount(lab)
        sens.append({"threshold": t, "clusters": int(len(sizes)), "multi_member": int((sizes > 1).sum()),
                     "largest": int(sizes.max())})

    m = _fit(X, config.CLUSTER_THRESHOLD)
    for t in ("clusters", "cluster_members", "linkage"):
        con.execute(f"DELETE FROM {t}")
    labels = m.labels_
    for c in sorted(set(labels)):
        idx = np.where(labels == c)[0]
        sim = X[idx] @ X[idx].T
        cohesion = 1.0 if len(idx) == 1 else float((sim.sum() - len(idx)) / (len(idx) * (len(idx) - 1)))
        cid = f"C{c + 1:04d}"
        con.execute("INSERT INTO clusters VALUES (?,?,?,?,?,?)",
                    (cid, len(idx), round(cohesion, 4), config.EMBED_MODEL, config.CLUSTER_THRESHOLD, "average"))
        con.executemany("INSERT INTO cluster_members VALUES (?,?)", [(cid, ids[i]) for i in idx])
    n = len(ids)
    node = lambda k: ids[k] if k < n else f"N{k}"  # internal merge nodes, scipy-style numbering
    for step, ((l, r), d) in enumerate(zip(m.children_, m.distances_)):
        con.execute("INSERT INTO linkage VALUES (?,?,?,?,?)", (step + 1, node(l), node(r), float(d), None))
    con.execute("INSERT OR REPLACE INTO params VALUES ('cluster_sensitivity', ?)", (json.dumps(sens),))
    con.commit()
    print(f"{n} statements -> {len(set(labels))} raw clusters at threshold {config.CLUSTER_THRESHOLD}")
    for s in sens:
        print("  sensitivity", s)


def _fit(X, t):
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=t,
                                   compute_distances=True).fit(X)


# ---- Semantic review -----------------------------------------------------------------------------
REVIEW_SCHEMA = llm.obj({"groups": {"type": "array", "items": llm.obj({
    "statement_ids": {"type": "array", "items": {"type": "string"}},
    "canonical_outcome": {"type": "string"},
    "deadline": {"type": "string", "description": "YYYY or YYYY-MM-DD shared by the group; empty if none"},
    "resolution_test": {"type": "string", "description": "How a judge would decide true/false"},
    "reason": {"type": "string"},
})}})

REVIEW_PROMPT = """These forecast statements were grouped automatically because their outcomes look similar.
Decide which statements are genuinely the SAME prediction.

Same prediction = same outcome, same scope, compatible conditions and the same deadline year.
- Opposite stances about the same outcome and date belong TOGETHER (dissent is preserved through stance).
- Split when scope differs (e.g. 'scientists supervise AI research' vs 'fully autonomous AI research'),
  when conditions change what is tested, or when deadline years differ.
- Do NOT split for a different month or date precision within the same year (2027-05 vs 2027-08 vs 2027 is
  the same deadline year), for different stated probabilities, or for small wording differences in scope.
- Every statement ID must appear in exactly one group. A statement may be alone in its group.
- canonical_outcome: one stance-neutral, testable sentence.

Statements:
{rows}"""


def review(con, max_chunk=30):
    for t in ("reviews", "predictions", "prediction_statements"):
        con.execute(f"DELETE FROM {t}")
    clusters = con.execute("SELECT cluster_id, size FROM clusters ORDER BY cluster_id").fetchall()
    stmt = {s["statement_id"]: s for s in con.execute("""SELECT s.*, e.name FROM statements s
                                                        JOIN experts e USING (expert_id)""")}
    members = {}
    for r in con.execute("SELECT cluster_id, statement_id FROM cluster_members ORDER BY statement_id"):
        members.setdefault(r["cluster_id"], []).append(r["statement_id"])

    jobs = []
    for c in clusters:
        ids = members[c["cluster_id"]]
        for i in range(0, len(ids), max_chunk) if len(ids) > 1 else []:
            jobs.append((c["cluster_id"], ids[i:i + max_chunk]))

    def run(job):
        cid, ids = job
        rows = "\n".join(
            f"- {i} | voice: {stmt[i]['name']} | outcome: {stmt[i]['outcome']} | scope: {stmt[i]['scope'] or '-'} | "
            f"conditions: {stmt[i]['conditions'] or '-'} | deadline: {stmt[i]['deadline'] or 'none'} | "
            f"stance: {stmt[i]['stance']}" for i in ids)
        return llm.call_json(con, "review", cid, REVIEW_PROMPT.format(rows=rows), REVIEW_SCHEMA)

    results = {}
    with ThreadPoolExecutor(config.LLM_WORKERS) as ex:
        futs = [(job, ex.submit(run, job)) for job in jobs]
        for job, f in futs:
            try:
                results[(job[0], tuple(job[1]))] = f.result()[0]
            except llm.BudgetExceeded as e:
                print("STOP:", e)
                break
            except Exception as e:
                print("review failed", job[0], e)

    pnum = 0

    def new_pred(cid, sids, outcome, deadline, test, flag=None):
        nonlocal pnum
        pnum += 1
        pid = f"P{pnum:04d}"
        con.execute("INSERT INTO predictions (prediction_id, cluster_id, canonical_outcome, deadline, resolution_test,"
                    " review_flag) VALUES (?,?,?,?,?,?)", (pid, cid, outcome, deadline, test, flag))
        con.executemany("INSERT INTO prediction_statements VALUES (?,?)", [(pid, s) for s in sids])
        return pid

    for c in clusters:
        cid, ids = c["cluster_id"], members[c["cluster_id"]]
        if len(ids) == 1:
            s = stmt[ids[0]]
            new_pred(cid, ids, s["outcome"], s["deadline"], "", None)
            continue
        for i in range(0, len(ids), max_chunk):
            chunk = ids[i:i + max_chunk]
            data = results.get((cid, tuple(chunk)))
            seen, out_ids = set(), []
            groups = data["groups"] if data else []
            for g in groups:
                sids = [s for s in dict.fromkeys(g["statement_ids"]) if s in chunk and s not in seen]
                if not sids:
                    continue
                seen.update(sids)
                out_ids.append(new_pred(cid, sids, g["canonical_outcome"], g["deadline"], g["resolution_test"]))
                rid = db.next_id(con, "reviews", "review_id", "V", 5)
                action = "keep" if len(sids) == len(chunk) else ("singleton" if len(sids) == 1 else "split")
                con.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?)",
                            (rid, cid, json.dumps(chunk), out_ids[-1] + ":" + ",".join(sids), action, g["reason"],
                             config.MODEL))
            for s in chunk:  # anything the reviewer dropped stays as its own flagged prediction
                if s not in seen:
                    new_pred(cid, [s], stmt[s]["outcome"], stmt[s]["deadline"], "",
                             "review_missing" if data else "review_failed")
    con.commit()
    print(f"{pnum} reviewed predictions from {len(clusters)} raw clusters ({len(jobs)} review calls)")


# ---- Tags ----------------------------------------------------------------------------------------
TAG_SCHEMA = llm.obj({"items": {"type": "array", "items": llm.obj({
    "prediction_id": {"type": "string"},
    "categories": {"type": "array", "items": {"type": "string", "enum": list(config.TAXONOMY)}},
    "evidence_query": {"type": "string", "description": "2-4 plain keywords naming the technology or topic, for paper/GitHub/forum search, e.g. 'humanoid robots' or 'AI coding agents'"},
    "wikipedia_article": {"type": "string", "description": "Exact title of the closest existing English Wikipedia article on the topic, e.g. 'Humanoid robot'"},
    "prediction_type": {"type": "string", "enum": ["trend", "milestone", "metric"],
                        "description": "trend = a lasting shift in adoption, capability, behaviour or markets; milestone = a one-off event or first occurrence (a ruling, launch, declaration, appointment); metric = a specific number or threshold is reached"},
})}})

TAG_PROMPT = """For each reviewed AI prediction, assign one or more category tags and one prediction type. Tags are filters only.
Categories:
{cats}

Predictions:
{rows}"""


def horizon(deadline):
    m = re.match(r"(\d{4})", deadline or "")
    if not m:
        return None, "no deadline stated"
    y = int(m.group(1))
    if config.SHORT[0] <= y <= config.SHORT[1]:
        return "Short term", None
    if config.LONG[0] <= y <= config.LONG[1]:
        return "Long term", None
    return None, f"deadline {y} outside 2027-2030"


def tag(con, batch=25):
    con.execute("DELETE FROM tags")
    preds = con.execute("SELECT prediction_id, canonical_outcome, deadline FROM predictions ORDER BY prediction_id").fetchall()
    cats = "\n".join(f"{k} {v}" for k, v in config.TAXONOMY.items())
    batches = [preds[i:i + batch] for i in range(0, len(preds), batch)]

    def run(b):
        rows = "\n".join(f"- {p['prediction_id']}: {p['canonical_outcome']}" for p in b)
        return llm.call_json(con, "tag", b[0]["prediction_id"], TAG_PROMPT.format(cats=cats, rows=rows), TAG_SCHEMA)

    with ThreadPoolExecutor(config.LLM_WORKERS) as ex:
        outs = list(ex.map(run, batches))
    valid = {p["prediction_id"] for p in preds}
    for data, _ in outs:
        for it in (data or {}).get("items", []):
            if it["prediction_id"] not in valid:
                continue
            for c in dict.fromkeys(it["categories"]):
                con.execute("INSERT OR IGNORE INTO tags VALUES (?,?,?)", (it["prediction_id"], "category", c))
            con.execute("INSERT OR IGNORE INTO tags VALUES (?,?,?)", (it["prediction_id"], "type", it["prediction_type"]))
            con.execute("UPDATE predictions SET evidence_query=?, wikipedia_article=? WHERE prediction_id=?",
                        (it["evidence_query"], it["wikipedia_article"], it["prediction_id"]))
    for p in preds:
        h, flag = horizon(p["deadline"])
        con.execute("UPDATE predictions SET horizon=?, timing_flag=? WHERE prediction_id=?", (h, flag, p["prediction_id"]))
        if h:
            con.execute("INSERT OR IGNORE INTO tags VALUES (?,?,?)", (p["prediction_id"], "horizon", h))
    con.commit()


# ---- Votes and ranks -----------------------------------------------------------------------------
def _prob_over_half(text):
    m = re.search(r"(\d{1,3})\s*%", text or "")
    return bool(m) and int(m.group(1)) > 50


def _voice_stance(stances_probs):
    sup = any(s == "support" or _prob_over_half(p) for s, p in stances_probs)
    opp = any(s == "oppose" for s, _ in stances_probs)
    if sup and opp:
        return "conflict", "same voice both supports and opposes; not counted, needs review"
    if sup:
        return "support", None
    if opp:
        return "oppose", None
    return stances_probs[0][0], None  # even / below_half / unclear: retained, not counted as a vote


def _competition_rank(items):
    """items: list of (id, support, oppose). Rank = 1 + number with a strictly better (support desc, oppose asc) key."""
    keys = sorted(((-s, o) for _, s, o in items))
    import bisect
    return {i: 1 + bisect.bisect_left(keys, (-s, o)) for i, s, o in items}


def rank(con):
    for t in ("votes", "ranks"):
        con.execute(f"DELETE FROM {t}")
    rows = con.execute("""SELECT ps.prediction_id, COALESCE(s.voice_id, s.expert_id) AS expert_id, s.statement_id, s.stance, s.stated_probability
                          FROM prediction_statements ps JOIN statements s USING (statement_id)""").fetchall()
    by = {}
    for r in rows:
        by.setdefault((r["prediction_id"], r["expert_id"]), []).append(r)
    tally = {}
    for (pid, eid), rs in by.items():
        stance, flag = _voice_stance([(r["stance"], r["stated_probability"]) for r in rs])
        con.execute("INSERT INTO votes VALUES (?,?,?,?,?)",
                    (pid, eid, stance, ",".join(r["statement_id"] for r in rs), flag))
        t = tally.setdefault(pid, [0, 0])
        t[0] += stance == "support"
        t[1] += stance == "oppose"

    preds = con.execute("SELECT prediction_id, horizon FROM predictions").fetchall()
    views = {"overall": [p["prediction_id"] for p in preds],
             "Short term": [p["prediction_id"] for p in preds if p["horizon"] == "Short term"],
             "Long term": [p["prediction_id"] for p in preds if p["horizon"] == "Long term"]}
    for view, pids in views.items():
        items = [(p, *tally.get(p, [0, 0])) for p in pids]
        for pid, rk in _competition_rank(items).items():
            s, o = tally.get(pid, [0, 0])
            con.execute("INSERT INTO ranks VALUES ('prediction',?,?,?,?,?)", (pid, view, rk, s, o))

    # Raw cluster ranking, kept separate (methodology): distinct voices across all members, before review.
    craw = con.execute("""SELECT cm.cluster_id, COALESCE(s.voice_id, s.expert_id) AS expert_id, s.stance, s.stated_probability FROM cluster_members cm
                          JOIN statements s USING (statement_id)""").fetchall()
    cv = {}
    for r in craw:
        cv.setdefault((r["cluster_id"], r["expert_id"]), []).append((r["stance"], r["stated_probability"]))
    ct = {}
    for (cid, _), sp in cv.items():
        st, _ = _voice_stance(sp)
        t = ct.setdefault(cid, [0, 0])
        t[0] += st == "support"
        t[1] += st == "oppose"
    items = [(c, *v) for c, v in ct.items()]
    for cid, rk in _competition_rank(items).items():
        con.execute("INSERT INTO ranks VALUES ('cluster',?,?,?,?,?)", (cid, "overall", rk, *ct[cid]))
    con.commit()


# ---- Coverage audit ------------------------------------------------------------------------------
def coverage(con):
    con.execute("DELETE FROM coverage")
    preds = con.execute("SELECT prediction_id, canonical_outcome FROM predictions").fetchall()
    if not preds:
        return
    P = embed([p["canonical_outcome"] for p in preds])
    for topic, desc in config.COVERAGE_TOPICS.items():
        sims = P @ embed([desc])[0]
        best = float(sims.max())
        status = "match" if best >= config.COVERAGE_MATCH else ("weak" if best >= config.COVERAGE_WEAK else "gap")
        hits = [preds[i]["prediction_id"] for i in np.argsort(-sims) if sims[i] >= config.COVERAGE_WEAK][:15]
        con.execute("INSERT INTO coverage VALUES (?,?,?,?)", (topic, status, round(best, 3), ",".join(hits)))
    con.commit()
