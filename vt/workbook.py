"""Stage: build one .xlsx workbook (uploaded to Drive as a Google Sheet).

The Composite tab's score and ranks are formulas over the group scores and the Weights tab, so editing a weight
re-ranks live. Group scores themselves are values computed in `score.py` (percentile scaling needs the whole set).
"""
import json

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import config, db

TABS = [("Ranks (support)", "view_ranks"), ("Features", "features"), ("Short term (support)", "view_short_term"),
        ("Long term (support)", "view_long_term"), ("Feature evidence", "feature_evidence"),
        ("Statements", "statements"), ("Voices", "experts"), ("Votes", "votes"), ("Review", "reviews"),
        ("Exclusions", "exclusions"), ("History", "history"), ("Accuracy", "accuracy"), ("Coverage", "coverage"),
        ("Articles", "articles"), ("Queries", "queries")]
HEADER_FILL = PatternFill("solid", fgColor="DDE4EE")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")


def _numeric(df):
    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c].replace("", None))
        except (ValueError, TypeError):
            pass
    return df


def build(con, label):
    exp = config.RUN_DIR / "export"
    manifest = json.loads((exp / "manifest.json").read_text())
    scores = pd.read_sql("SELECT * FROM scores", con)
    n = len(scores)
    last = n + 1
    groups = config.SCORE_GROUPS

    readme = pd.DataFrame([
        ["Run", f"{config.RUN_ID} ({label})"],
        ["Window", f"Sources published {config.FROM} to {config.THROUGH}"],
        ["Counts", ", ".join(f"{k} {v}" for k, v in manifest["row_counts"].items()
                             if k in ("queries", "articles", "statements", "predictions", "experts"))],
        ["Models", f"{config.MODEL} for reading; {config.EMBED_MODEL} for grouping (threshold {config.CLUSTER_THRESHOLD})"],
        ["Composite", "Weighted average of eight group scores; weights are the yellow cells on the Weights tab. "
                      "Change a weight and the Composite tab's score and ranks update"],
        ["Scaling", "Each feature is a 0-1 percentile among predictions that have it. Accuracy and maturity are used "
                    "as they are. A group with no data is set to a neutral 0.5 and listed under 'Neutral groups'"],
        ["Support rank", "The methodology's original ranking: distinct supporters, then fewer opponents, ties equal"],
        ["Caveat", "Much of the evidence is topic-level. The score describes support and momentum behind an idea in "
                   "this sample, not the probability that the prediction comes true"],
        ["Known gaps", "Reddit blocked unauthenticated search; X/Twitter not collected (paid API)"],
        ["Spend", f"₹{manifest['spend_inr']}"],
    ], columns=["Item", "Value"])

    weights = pd.DataFrame([[label_, desc, w, ", ".join(feats)] for _, label_, w, feats, desc in groups],
                           columns=["Group", "Built from", "Weight (%)", "Features used"])

    comp = pd.DataFrame({
        "Rank": [f"=RANK(F{r},$F$2:$F${last},0)" for r in range(2, last + 1)],
        "ID": scores["prediction_id"], "Prediction": scores["canonical_outcome"], "Horizon": scores["horizon"],
        "Deadline": scores["deadline"].fillna("").astype(str).map(lambda d: d and "'" + d if "-" in d else d),
        "Score": [f"=MMULT(L{r}:{get_column_letter(11 + len(groups))}{r},Weights!$C$2:$C${len(groups) + 1})"
                  f"/SUM(Weights!$C$2:$C${len(groups) + 1})"
                  for r in range(2, last + 1)],
        "Short-term rank": [f'=IF(D{r}="Short term",COUNTIFS($D$2:$D${last},"Short term",$F$2:$F${last},">"&F{r})+1,"")'
                            for r in range(2, last + 1)],
        "Long-term rank": [f'=IF(D{r}="Long term",COUNTIFS($D$2:$D${last},"Long term",$F$2:$F${last},">"&F{r})+1,"")'
                           for r in range(2, last + 1)],
        "Support rank": scores["support_rank"], "Supporters": scores["supporters"], "Opponents": scores["opponents"],
    })
    for key, label_, *_ in groups:
        comp[label_] = scores[f"g_{key}"]
    comp["Feature coverage"] = scores["feature_coverage"]
    comp["Neutral groups"] = scores["neutral_groups"]
    ptype = pd.read_sql("SELECT prediction_id, tag_value FROM tags WHERE tag_type='type'", con)
    comp["Type"] = scores["prediction_id"].map(dict(zip(ptype.prediction_id, ptype.tag_value))).fillna("")

    out = config.RUN_DIR / f"VT2027_{label.replace(' ', '_')}.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        readme.to_excel(w, sheet_name="Read me", index=False)
        comp.to_excel(w, sheet_name="Composite", index=False)
        weights.to_excel(w, sheet_name="Weights", index=False)
        for name, f in TABS:
            p = exp / f"{f}.csv"
            if p.exists():
                _numeric(pd.read_csv(p, dtype=str, keep_default_na=False)).to_excel(w, sheet_name=name, index=False)
        wb = w.book
        ws = wb["Weights"]
        tr = len(groups) + 3
        ws.cell(tr, 1, "Total").font = Font(bold=True)
        ws.cell(tr, 3, f"=SUM(C2:C{len(groups) + 1})").font = Font(bold=True)
        ws.cell(tr + 1, 1, "Yellow cells are inputs. Weights need not add to 100: the score divides by the total.")
        for r in range(2, len(groups) + 2):
            ws.cell(r, 3).fill = INPUT_FILL
        ws.cell(tr + 2, 1, "Source: starting weights approved by the user, 2026-12-25")
        for sheet in wb.worksheets:
            sheet.freeze_panes = "A2"
            for c in sheet[1]:
                c.font, c.fill = Font(bold=True), HEADER_FILL
            for i, col in enumerate(sheet.iter_cols(min_row=1, max_row=min(sheet.max_row, 60)), 1):
                width = max(len(str(c.value or "")) for c in col)
                sheet.column_dimensions[get_column_letter(i)].width = min(max(10, width * 0.9), 60)
        wc = wb["Composite"]
        wc.column_dimensions["C"].width = 70
        for row in wc.iter_rows(min_row=2, min_col=3, max_col=3):
            row[0].alignment = Alignment(wrap_text=True, vertical="top")
        for row in wc.iter_rows(min_row=2, min_col=6, max_col=6):
            row[0].number_format = "0.000"
        wc.auto_filter.ref = f"A1:{get_column_letter(wc.max_column)}{last}"
    print(f"workbook: {out} ({out.stat().st_size // 1024} KB)")
    return out
