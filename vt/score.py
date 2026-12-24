"""Stage: composite score from the feature matrix, with the approved starting weights.

Scaling: each feature becomes a 0-1 percentile among predictions that have it ((rank - 1) / (n - 1), ties averaged).
Percentiles depend only on order, so heavy-tailed counts need no log transform. Accuracy and maturity already
sit on 0-1 and are used as they are. A group is the mean of its available features; a group with none gets a
neutral 0.5 and is listed in `neutral_groups`. The sheet recomputes the score from these group values and the
Weights tab, so changing a weight there re-ranks live.
"""
import pandas as pd

from . import config


def _pct(s):
    s = pd.to_numeric(s, errors="coerce")
    n = s.notna().sum()
    if n <= 1:
        return s.where(s.isna(), 0.5)
    return (s.rank(method="average") - 1) / (n - 1)


def score(con):
    f = pd.read_sql("SELECT * FROM features", con)
    rel = pd.read_sql("""SELECT prediction_id, relevance FROM feature_evidence
                         WHERE source='applied' AND metric='maturity_label'""", con)
    f = f.merge(rel, on="prediction_id", how="left")
    applied_ok = f["relevance"].isin(["direct", "topic"])

    f["support_net"] = f["supporters"].fillna(0) - f["opponents"].fillna(0)
    f["applied_maturity_level"] = f["applied_maturity"].map(config.MATURITY_LEVEL)
    for c in ("applied_maturity_level", "applied_deployments", "applied_investing_companies", "applied_funding_rounds"):
        if c not in f:
            f[c] = None
        f.loc[~applied_ok, c] = None  # evidence judged not relevant to this prediction is not used

    scaled = pd.DataFrame({"prediction_id": f["prediction_id"]})
    for c in {c for _, _, _, feats, _ in config.SCORE_GROUPS for c in feats}:
        col = f[c] if c in f else pd.Series([None] * len(f))
        scaled[c] = (pd.to_numeric(col, errors="coerce") if c in ("supporter_pooled_accuracy", "applied_maturity_level", "source_authority_max", "source_authority_mean")
                     else _pct(col))

    out = f[["prediction_id", "canonical_outcome", "horizon", "deadline", "supporters", "opponents",
             "overall_rank", "feature_coverage"]].rename(columns={"overall_rank": "support_rank"})
    neutral = [[] for _ in range(len(f))]
    for key, _, _, feats, _ in config.SCORE_GROUPS:
        g = scaled[feats].mean(axis=1, skipna=True)
        for i in g[g.isna()].index:
            neutral[i].append(key)
        out[f"g_{key}"] = g.fillna(0.5).round(4)
    total = sum(w for _, _, w, _, _ in config.SCORE_GROUPS)
    out["score"] = sum(out[f"g_{k}"] * w for k, _, w, _, _ in config.SCORE_GROUPS) / total
    out["score"] = out["score"].round(4)
    out["score_rank"] = out["score"].rank(method="min", ascending=False).astype(int)
    out["neutral_groups"] = [", ".join(n) for n in neutral]
    out = out.sort_values(["score_rank", "prediction_id"])
    out.to_sql("scores", con, if_exists="replace", index=False)
    scaled.to_sql("scaled_features", con, if_exists="replace", index=False)
    con.commit()
    print(f"scores: {len(out)} predictions; groups filled neutral on average "
          f"{sum(len(n) for n in neutral) / max(len(out), 1):.1f} of {len(config.SCORE_GROUPS)}")
    return out
