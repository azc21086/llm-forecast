"""Account segments (paper, Table 3): which teams, projects, keys or users drive usage, and
where forecast error concentrates.

The paper grouped accounts active on at least 14 of the last 28 days into five segments using
only features from that 28-day history: scale, activity, volatility, trend and peak-day share.
It fitted clusters on those features. Here the same features feed fixed rules with the same
five labels, so results are stable and explainable on anyone's data:

  Declining     trend below -35 percent in logs (last 14 days against the 14 before)
  Ramping       trend above +35 percent in logs
  Intermittent  active fewer than 21 of 28 days, peak day above 20 percent of volume, or
                day-to-day variation above 1.0
  Steady, heavy the largest remaining accounts, together carrying 85 percent of steady volume
  Steady, mid-size the rest

The paper's finding, tested here on the user's own history: a trailing average over-forecasts
declining accounts, and switching only those to the recent level cuts their error.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import pandas as pd

SEGMENTS = ["Steady, heavy", "Steady, mid-size", "Intermittent", "Declining", "Ramping"]


def _label(X: np.ndarray, t: int, L28: int) -> np.ndarray:
    win = X[:, t - L28:t]
    total = win.sum(axis=1)
    active = (win > 0).sum(axis=1)
    eligible = active >= L28 / 2
    half = L28 // 2
    trend = np.log((win[:, half:].sum(axis=1) + 1) / (win[:, :half].sum(axis=1) + 1))
    mean = win.mean(axis=1)
    cv = np.divide(win.std(axis=1), mean, out=np.zeros_like(mean), where=mean > 0)
    peak = np.divide(win.max(axis=1), total, out=np.zeros_like(total), where=total > 0)
    lab = np.array([None] * len(X), dtype=object)
    lab[eligible] = "steady"
    lab[eligible & ((active < 0.75 * L28) | (peak > 0.2) | (cv > 1.0))] = "Intermittent"
    lab[eligible & (trend > 0.35)] = "Ramping"
    lab[eligible & (trend < -0.35)] = "Declining"
    steady = np.where(lab == "steady")[0]
    if len(steady):
        order = steady[np.argsort(-total[steady])]
        cum = np.cumsum(total[order]) / max(total[order].sum(), 1)
        heavy = order[: int(np.searchsorted(cum, 0.85) + 1)]
        lab[steady] = "Steady, mid-size"
        lab[heavy] = "Steady, heavy"
    return lab


def account_segments(df: pd.DataFrame, horizon_days: int = 28) -> Optional[Dict]:
    """Segment table, current members and the forecast-rule check. None if no account column."""
    if "account" not in df or df["account"].isna().all():
        return None
    g = df.dropna(subset=["account"]).groupby(["account", "date"])["tokens"].sum()
    piv = g.unstack("date").fillna(0.0)
    dates = pd.DatetimeIndex(piv.columns)
    full = pd.date_range(dates.min(), dates.max(), freq="D")
    piv = piv.reindex(columns=full, fill_value=0.0)
    X = piv.to_numpy(float)
    names = list(piv.index)
    n = X.shape[1]
    L28 = 28
    H = max(1, horizon_days)
    if n < 2 * L28:
        return {"note": "Account segments need at least 8 weeks of daily data."}

    rows = {s: {"accounts": 0, "volume": 0.0, "next": 0.0, "hist": 0.0, "below": 0, "obs": 0} for s in SEGMENTS}
    err = {"trailing": [0.0, 0.0], "recent": [0.0, 0.0], "switch": [0.0, 0.0]}
    seg_err = {s: {"trailing": 0.0, "recent": 0.0, "act": 0.0} for s in SEGMENTS}
    origins = list(range(L28, n - L28 + 1, 7))
    for t in origins:
        lab = _label(X, t, L28)
        hist = X[:, t - L28:t].sum(axis=1)
        nxt = X[:, t:t + L28].sum(axis=1)
        for s in SEGMENTS:
            m = lab == s
            r = rows[s]
            r["accounts"] += int(m.sum()); r["volume"] += hist[m].sum()
            r["next"] += nxt[m].sum(); r["hist"] += hist[m].sum()
            r["below"] += int((nxt[m] < 0.5 * hist[m]).sum()); r["obs"] += int(m.sum())
        if t + H <= n:
            act = X[:, t:t + H].sum(axis=1)
            trailing = X[:, t - L28:t].mean(axis=1) * H
            recent = X[:, t - 7:t].mean(axis=1) * H
            switch = np.where(lab == "Declining", recent, trailing)
            e = lab != None  # noqa: E711
            for k, f in (("trailing", trailing), ("recent", recent), ("switch", switch)):
                err[k][0] += np.abs(f - act)[e].sum(); err[k][1] += act[e].sum()
            for s in SEGMENTS:
                m = lab == s
                seg_err[s]["trailing"] += np.abs(trailing - act)[m].sum()
                seg_err[s]["recent"] += np.abs(recent - act)[m].sum()
                seg_err[s]["act"] += act[m].sum()

    tot_acc = sum(r["accounts"] for r in rows.values()) or 1
    tot_vol = sum(r["volume"] for r in rows.values()) or 1
    table = pd.DataFrame([{
        "segment": s,
        "share_of_accounts": rows[s]["accounts"] / tot_acc,
        "share_of_volume": rows[s]["volume"] / tot_vol,
        "next_28d_vs_history": rows[s]["next"] / rows[s]["hist"] if rows[s]["hist"] else np.nan,
        "share_falling_below_half": rows[s]["below"] / rows[s]["obs"] if rows[s]["obs"] else np.nan,
        "error_28d_avg": seg_err[s]["trailing"] / seg_err[s]["act"] if seg_err[s]["act"] else np.nan,
        "error_recent_level": seg_err[s]["recent"] / seg_err[s]["act"] if seg_err[s]["act"] else np.nan,
    } for s in SEGMENTS])

    lab_now = _label(X, n, L28)
    last28 = X[:, n - L28:].sum(axis=1)
    current = pd.DataFrame({"account": names, "segment": lab_now, "tokens_last_28d": last28})
    current = current.dropna(subset=["segment"]).sort_values(["segment", "tokens_last_28d"], ascending=[True, False])
    counts = current["segment"].value_counts().reindex(SEGMENTS, fill_value=0)

    def w(k):
        return err[k][0] / err[k][1] if err[k][1] else np.nan
    rule = {"error_28d_avg_all": w("trailing"), "error_recent_level_all": w("recent"),
            "error_switch_declining_to_recent": w("switch")}
    d = table.set_index("segment").loc["Declining"]
    if np.isfinite(d["error_28d_avg"]) and d["error_28d_avg"] > 0:
        rule["declining_error_cut_pct"] = (1 - d["error_recent_level"] / d["error_28d_avg"]) * 100
    else:
        rule["declining_error_cut_pct"] = np.nan
    if np.isfinite(rule["error_switch_declining_to_recent"]):
        rule["best_rule"] = min(("28-day average for every account", rule["error_28d_avg_all"]),
                                ("Recent level for every account", rule["error_recent_level_all"]),
                                ("Recent level for declining accounts only", rule["error_switch_declining_to_recent"]),
                                key=lambda x: x[1] if np.isfinite(x[1]) else math.inf)[0]
    return {"table": table, "current": current, "counts_now": counts.to_dict(), "rule_check": rule,
            "accounts": len(names), "origins": len(origins),
            "declining_now": current.loc[current["segment"] == "Declining", "account"].head(10).tolist(),
            "ramping_now": current.loc[current["segment"] == "Ramping", "account"].head(10).tolist()}
