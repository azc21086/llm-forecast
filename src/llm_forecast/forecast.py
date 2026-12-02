"""Replacement and Expansion forecasting of LLM token demand (simplified open version),
with a comparison against standard methods on the user's own history.

Layers, each answering one planning question:
  Recent level   how much is each model running at right now? (last full week, scaled)
  Provider level how much will each provider sell? (median of three rules on weekly totals)
  Replacement    which of a provider's models will take that volume? (lifecycle stage
                 multipliers, rescaled inside the provider so share moves between siblings)
  Expansion      how much will market growth and launches add? (g times 1 + rho * (u - 1))

All learned quantities use only forecast windows that closed before each forecast date.
Paper: Chopra, "Replacement and Expansion: Forecasting LLM Token Demand Under Rapid Model
Turnover" (IEEE Access, under review). Companion code: Zenodo 10.5281/zenodo.24575344.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

STAGES = ["new", "young", "ramping", "fading", "sibling_launched", "mature"]
STAGE_LABELS = {"new": "New", "young": "Young", "ramping": "Ramping", "fading": "Fading",
                "sibling_launched": "Sibling launched", "mature": "Mature"}

DEFAULT_LAUNCH_LIFT = 1.19          # paper, test period: net lift from a launch that catches on
DEFAULT_LAUNCH_PROB_28D = 0.33      # paper, test period: chance of such a launch per 28 days
SHRINK_K = 30                       # shrinkage constant for stage multipliers
TESTED_MAX_DAYS = 56                # longest horizon in the paper's evaluation

METHOD_LABELS = {
    "framework": "Replacement and Expansion (this tool)",
    "recent_level": "Recent level (last full week)",
    "avg28": "28-day average",
    "holt_winters": "Holt-Winters, weekly season",
    "linear_trend": "Linear trend (last 8 weeks)",
    "gbm": "Gradient boosting",
}


def parse_horizon(h) -> int:
    """'28d' -> 28, '8w' -> 56, '3m' -> 91, 28 -> 28 (days)."""
    if isinstance(h, (int, float)):
        return int(h)
    m = re.fullmatch(r"\s*(\d+)\s*([dwmy]?)\s*", str(h).lower())
    if not m:
        raise ValueError(f"Horizon '{h}' not understood. Use e.g. 30d, 8w or 3m.")
    n, unit = int(m.group(1)), m.group(2) or "d"
    if unit == "m":
        return int(round(n * 30.44))
    return n * {"d": 1, "w": 7, "y": 365}[unit]


def _period_days(dates) -> int:
    if len(dates) < 2:
        return 1
    d = int(pd.Series(pd.DatetimeIndex(dates)).sort_values().diff().dt.days.median())
    return 1 if d <= 1 else 7 if d <= 8 else 30


def _freq_alias(period_days: int) -> str:
    return {1: "D", 7: "W-MON", 30: "MS"}[period_days]


def _holt_damped(y, steps: int, alpha=0.5, beta=0.1, phi=0.9) -> float:
    y = np.asarray(y, dtype=float)
    if len(y) < 3:
        return float(y[-1] * steps) if len(y) else 0.0
    level, trend = y[0], y[1] - y[0]
    for v in y[1:]:
        prev = level
        level = alpha * v + (1 - alpha) * (level + phi * trend)
        trend = beta * (level - prev) + (1 - beta) * phi * trend
    total, damp = 0.0, 0.0
    for i in range(1, steps + 1):
        damp += phi ** i
        total += level + damp * trend
    return max(total, 0.0)


def _weighted_quantile(values, weights, q):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    ok = np.isfinite(values) & (weights > 0)
    if ok.sum() == 0:
        return np.nan
    v, w = values[ok], weights[ok]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w) / w.sum()
    return float(np.interp(q, cw, v))


def _t_cdf(x: float, df: int) -> float:
    try:
        from scipy.stats import t as student_t
        return float(student_t.cdf(x, df))
    except Exception:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int) -> Optional[float]:
    """Two-sided p-value that methods a and b have equal accuracy (HAC variance with Bartlett
    weights and Harvey-Leybourne-Newbold correction), as in the paper."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    if n < 8 or np.allclose(d, 0):
        return None
    dbar = d.mean()
    dc = d - dbar
    q = max(1, h)
    var = (dc @ dc) / n
    for j in range(1, min(q, n - 1) + 1):
        var += 2 * (1 - j / (q + 1)) * (dc[j:] @ dc[:-j]) / n
    if var <= 0:
        return None
    dm = dbar / math.sqrt(var / n)
    hln = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-9))
    stat = dm * hln
    return float(2 * (1 - _t_cdf(abs(stat), n - 1)))


@dataclass
class ForecastResult:
    models: pd.DataFrame
    providers: pd.DataFrame
    total: Dict
    params: Dict
    accuracy: Dict
    comparison: pd.DataFrame
    stages: pd.DataFrame
    notes: List[str] = field(default_factory=list)
    history: Optional[pd.DataFrame] = None
    accounts: Optional[Dict] = None


class _Panel:
    def __init__(self, df: pd.DataFrame):
        g = df.groupby(["date", "provider", "model"], as_index=False)[["tokens", "cost"]].sum(min_count=1)
        dates = pd.DatetimeIndex(sorted(g["date"].unique()))
        self.period_days = _period_days(dates)
        full = pd.date_range(dates.min(), dates.max(), freq=_freq_alias(self.period_days))
        if len(full) < len(dates):
            full = dates
        piv = g.pivot_table(index=["provider", "model"], columns="date", values="tokens",
                            aggfunc="sum").reindex(columns=full).fillna(0.0)
        self.keys = list(piv.index)
        self.dates = full
        self.X = piv.to_numpy(dtype=float)
        self.providers = sorted({p for p, _ in self.keys})
        self.pidx = np.array([self.providers.index(p) for p, _ in self.keys])
        self.P = np.vstack([self.X[self.pidx == j].sum(axis=0) for j in range(len(self.providers))])
        nz = self.X > 0
        self.first = np.where(nz.any(axis=1), nz.argmax(axis=1), self.X.shape[1])
        cost = g.dropna(subset=["cost"])
        self.cost = cost.groupby(["provider", "model", "date"])["cost"].sum() if len(cost) else None
        self.n = self.X.shape[1]

    def periods(self, days: float) -> int:
        return max(1, int(round(days / self.period_days)))


class _Engine:
    def __init__(self, panel: _Panel, horizon_days: int):
        self.pn = panel
        self.Hd = horizon_days
        self.H = max(1, int(math.ceil(horizon_days / panel.period_days)))
        self.cycle = panel.periods(7) if panel.period_days == 1 else 1
        self.L28 = panel.periods(28)
        self.L14 = max(1, self.L28 // 2)
        self.layers_on = horizon_days >= 14

    def stage_at(self, t: int) -> np.ndarray:
        """Lifecycle stage at the forecast date (paper, Table 4; later rules take precedence)."""
        pn, X = self.pn, self.pn.X
        age_days = np.where(pn.first == 0, np.inf, (t - pn.first) * pn.period_days).astype(float)
        last = X[:, max(0, t - self.L14):t].sum(axis=1)
        prev = X[:, max(0, t - self.L28):max(0, t - self.L14)].sum(axis=1)
        trend = np.log((last + 1) / (prev + 1))
        c = min(self.cycle, t)
        wk = X[:, t - c:t].sum(axis=1)
        pwk = np.array([wk[pn.pidx == pn.pidx[i]].sum() for i in range(len(X))])
        share = np.divide(wk, pwk, out=np.zeros_like(wk), where=pwk > 0)
        launched = (age_days < 28) & (share >= 0.10)
        stage = np.array(["mature"] * len(X), dtype=object)
        stage[trend > 0.35] = "ramping"
        for i in range(len(X)):
            sib = launched & (pn.pidx == pn.pidx[i])
            sib[i] = False
            if sib.any():
                stage[i] = "sibling_launched"
        stage[trend < -0.35] = "fading"
        stage[(age_days >= 28) & (age_days < 56)] = "young"
        stage[age_days < 28] = "new"
        return stage

    def inputs(self, t: int) -> Dict:
        pn, X = self.pn, self.pn.X
        c = min(self.cycle, t)
        backbone = X[:, t - c:t].mean(axis=1) * self.H
        trailing = X[:, max(0, t - self.L28):t].mean(axis=1) * self.H
        k_max = min(26, t // self.cycle)
        T = np.zeros(len(pn.providers))
        n_cycles = self.H / self.cycle
        for j in range(len(pn.providers)):
            blocks = [pn.P[j, t - k * self.cycle:t - (k - 1) * self.cycle].sum() for k in range(k_max, 0, -1)]
            if not blocks:
                continue
            last = blocks[-1] * n_cycles
            med4 = float(np.median(blocks[-4:])) * n_cycles
            steps = max(1, int(round(n_cycles)))
            holt = _holt_damped(blocks, steps) * (n_cycles / steps)
            T[j] = float(np.median([last, med4, holt]))
        return {"t": t, "backbone": backbone, "trailing": trailing, "T": T, "stage": self.stage_at(t)}

    def realized(self, t: int):
        return self.pn.X[:, t:t + self.H].sum(axis=1), self.pn.P[:, t:t + self.H].sum(axis=1)

    def launch_windows(self, t: int) -> np.ndarray:
        pn = self.pn
        flag = np.zeros(len(pn.providers), dtype=bool)
        new = (pn.first >= t) & (pn.first < t + self.H)
        if new.any():
            Xw, Pw = self.realized(t)
            for i in np.where(new)[0]:
                j = pn.pidx[i]
                if Pw[j] > 0 and Xw[i] / Pw[j] >= 0.10:
                    flag[j] = True
        return flag

    def launch_rate(self, t_now: int) -> Optional[float]:
        pn = self.pn
        start = max(0, t_now - pn.periods(365))
        days = (t_now - start) * pn.period_days
        if days < 120:
            return None
        launches = 0
        for i in np.where((pn.first > max(start, 0)) & (pn.first < t_now))[0]:
            j, f = pn.pidx[i], pn.first[i]
            vol = pn.X[i, f:min(f + self.L28, t_now)].sum()
            pv = pn.P[j, f:min(f + self.L28, t_now)].sum()
            if pv > 0 and vol / pv >= 0.10:
                launches += 1
        active = int((pn.P[:, start:t_now].sum(axis=1) > 0).sum())
        if launches < 2 or active == 0:
            return None
        return launches / (active * days)

    def learn(self, records: List[Dict], t_now: int, overrides: Dict) -> Dict:
        closed = [r for r in records if r["t"] + self.H <= t_now]
        mult, counts = {}, {}
        for s in STAGES:
            num = den = 0.0
            n = 0
            for r in closed:
                m = (r["stage"] == s) & (r["backbone"] > 0)
                num += r["realized"][m].sum()
                den += r["backbone"][m].sum()
                n += int(m.sum())
            raw = float(np.clip(num / den if den > 0 else 1.0, 0.2, 5.0))
            mult[s] = 1.0 + (raw - 1.0) * n / (n + SHRINK_K)
            counts[s] = n
        no_l = [(r["P_real"][~r["launch"]].sum(), r["A_total"][~r["launch"]].sum()) for r in closed]
        yes_l = [(r["P_real"][r["launch"]].sum(), r["A_total"][r["launch"]].sum()) for r in closed]
        n_no = sum(int((~r["launch"] & (r["A_total"] > 0)).sum()) for r in closed)
        n_yes = sum(int((r["launch"] & (r["A_total"] > 0)).sum()) for r in closed)
        g_est = u_est = None
        if n_no >= 6 and sum(d for _, d in no_l) > 0:
            g_est = float(np.clip(sum(a for a, _ in no_l) / sum(d for _, d in no_l), 0.6, 1.6))
        g = overrides.get("growth") or (g_est if g_est is not None else 1.0)
        if n_yes >= 3 and sum(d for _, d in yes_l) > 0:
            u_est = float(np.clip((sum(a for a, _ in yes_l) / sum(d for _, d in yes_l)) / g, 1.0, 2.0))
        u = overrides.get("launch_lift") or (u_est if u_est is not None else DEFAULT_LAUNCH_LIFT)
        lam = self.launch_rate(t_now)
        if overrides.get("launch_prob") is not None:
            rho, rho_src = float(overrides["launch_prob"]), "set by you"
        elif lam is not None:
            rho, rho_src = 1 - math.exp(-lam * self.Hd), "estimated from your launches"
        else:
            lam_def = -math.log(1 - DEFAULT_LAUNCH_PROB_28D) / 28
            rho, rho_src = 1 - math.exp(-lam_def * self.Hd), "public-market default from the paper"
        return {
            "stage_multipliers": mult, "stage_counts": counts, "growth_g": g,
            "growth_source": "set by you" if overrides.get("growth") else
            ("estimated from your history" if g_est is not None else "not enough history, set to 1.0"),
            "launch_lift_u": u, "launch_lift_source": "set by you" if overrides.get("launch_lift") else
            ("estimated from your history" if u_est is not None else "public-market default from the paper"),
            "launch_prob_rho": rho, "launch_prob_source": rho_src,
            "windows_without_launch": n_no, "windows_with_launch": n_yes,
        }

    def forecast(self, inp: Dict, prm: Optional[Dict]) -> Dict:
        pn = self.pn
        bb = inp["backbone"]
        if not self.layers_on or prm is None:
            z = np.zeros_like(bb)
            return {"final": bb.copy(), "level": z, "replacement": z, "expansion": z}
        m = np.array([prm["stage_multipliers"][s] for s in inp["stage"]])
        score = bb * m
        T = inp["T"]
        A_model = np.zeros_like(bb)
        level_only = np.zeros_like(bb)
        for j in range(len(pn.providers)):
            idx = pn.pidx == j
            sb, ss = bb[idx].sum(), score[idx].sum()
            if sb > 0:
                level_only[idx] = T[j] * bb[idx] / sb
            if ss > 0:
                A_model[idx] = T[j] * score[idx] / ss
        E = prm["growth_g"] * (1 + prm["launch_prob_rho"] * (prm["launch_lift_u"] - 1))
        final = A_model * E
        return {"final": final, "level": level_only - bb, "replacement": A_model - level_only,
                "expansion": final - A_model}


# ----------------------------------------------------------------------------- baselines

def _hw_states(X: np.ndarray, m: int, alpha=0.3, beta=0.05, gamma=0.2, phi=0.98):
    """Additive Holt-Winters run once through each series; state before each period."""
    k, n = X.shape
    lev = np.zeros((k, n + 1)); tr = np.zeros((k, n + 1)); sea = np.zeros((k, n + 1, m))
    l = X[:, :m].mean(axis=1) if n >= m else X.mean(axis=1)
    b = np.zeros(k)
    s = (X[:, :m] - l[:, None]) if (m > 1 and n >= m) else np.zeros((k, m))
    for t in range(n):
        lev[:, t], tr[:, t], sea[:, t] = l, b, s
        y = X[:, t]
        si = s[:, t % m]
        l_new = alpha * (y - si) + (1 - alpha) * (l + phi * b)
        b = beta * (l_new - l) + (1 - beta) * phi * b
        s = s.copy()
        s[:, t % m] = gamma * (y - l_new) + (1 - gamma) * si
        l = l_new
    lev[:, n], tr[:, n], sea[:, n] = l, b, s
    return lev, tr, sea, phi


def _hw_forecast(states, t: int, H: int, m: int) -> np.ndarray:
    lev, tr, sea, phi = states
    total = np.zeros(lev.shape[0])
    damp = 0.0
    for h in range(1, H + 1):
        damp += phi ** h
        total += np.clip(lev[:, t] + damp * tr[:, t] + sea[:, t, (t + h - 1) % m], 0, None)
    return total


def _linear_forecast(X: np.ndarray, t: int, H: int, window: int) -> np.ndarray:
    w = min(window, t)
    if w < 3:
        return X[:, t - 1] * H if t else np.zeros(X.shape[0])
    Y = X[:, t - w:t]
    x = np.arange(w, dtype=float)
    xm = x.mean()
    b = ((Y - Y.mean(axis=1, keepdims=True)) * (x - xm)).sum(axis=1) / ((x - xm) ** 2).sum()
    a = Y.mean(axis=1) - b * xm
    future = np.arange(w, w + H, dtype=float)
    return np.clip(a[:, None] + b[:, None] * future[None, :], 0, None).sum(axis=1)


def _gbm_features(rec, eng) -> np.ndarray:
    inp = rec["inp"]
    stage = inp["stage"]
    pn = eng.pn
    t = rec["t"]
    age = np.where(pn.first == 0, 999, np.clip((t - pn.first) * pn.period_days, -1, 999))
    feats = [np.log1p(inp["backbone"]), np.log1p(inp["trailing"]),
             np.log1p(inp["backbone"]) - np.log1p(inp["trailing"]), age]
    feats += [(stage == s).astype(float) for s in STAGES]
    return np.column_stack(feats)


# ----------------------------------------------------------------------------- main

def forecast_tokens(df: pd.DataFrame, horizon="28d", growth: Optional[float] = None,
                    launch_lift: Optional[float] = None, launch_prob: Optional[float] = None,
                    prices: Optional[pd.DataFrame] = None, compare: bool = True,
                    with_ml: bool = False) -> ForecastResult:
    """Forecast tokens (and spend, when costs or prices are known) by model and provider, and
    compare against standard methods on the user's own history.

    df       : output of readers.load_tokens
    horizon  : '30d', '8w', '3m' or a number of days
    growth, launch_lift, launch_prob : optional overrides for the expansion allowance
    prices   : optional table with columns model, price_per_million
    compare  : also backtest Holt-Winters and a linear trend (recent level and the 28-day
               average are always compared)
    with_ml  : also backtest gradient boosting (needs scikit-learn)
    """
    Hd = parse_horizon(horizon)
    pn = _Panel(df)
    eng = _Engine(pn, Hd)
    overrides = {"growth": growth, "launch_lift": launch_lift, "launch_prob": launch_prob}
    notes: List[str] = []
    m_season = 7 if pn.period_days == 1 else 1
    hw = _hw_states(pn.X, m_season) if compare else None

    min_hist = max(2 * eng.L28, 2 * eng.cycle)
    step = pn.periods(7)
    records = []
    for t in range(min_hist, pn.n - eng.H + 1, step):
        inp = eng.inputs(t)
        Xr, Pr = eng.realized(t)
        records.append({"t": t, "stage": inp["stage"], "backbone": inp["backbone"], "realized": Xr,
                        "P_real": Pr, "A_total": inp["T"], "launch": eng.launch_windows(t), "inp": inp})

    methods = ["framework", "recent_level", "avg28"]
    if compare:
        methods += ["holt_winters", "linear_trend"]
    gbm_ok = False
    if with_ml:
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: F401
            methods.append("gbm")
            gbm_ok = True
        except Exception:
            notes.append("Gradient boosting skipped: install scikit-learn to include it.")

    agg = {m: {"abs_m": 0.0, "abs_p": 0.0, "abs_t": 0.0, "bias": 0.0, "act": 0.0, "naive": 0.0,
               "loss": []} for m in methods}
    errs = {"model": [], "provider": [], "total": []}
    cover = [0, 0]
    used = 0
    for k, rec in enumerate(records):
        if k < 4:
            continue
        prm = eng.learn(records, rec["t"], overrides)
        A = rec["realized"]
        prev = pn.X[:, max(0, rec["t"] - eng.H):rec["t"]].sum(axis=1) * (eng.H / max(1, min(eng.H, rec["t"])))
        fc = {"framework": eng.forecast(rec["inp"], prm)["final"], "recent_level": rec["backbone"],
              "avg28": rec["inp"]["trailing"]}
        if compare:
            fc["holt_winters"] = _hw_forecast(hw, rec["t"], eng.H, m_season)
            fc["linear_trend"] = _linear_forecast(pn.X, rec["t"], eng.H, pn.periods(56))
        if gbm_ok:
            closed = [r for r in records[:k] if r["t"] + eng.H <= rec["t"]]
            if len(closed) >= 6:
                from sklearn.ensemble import HistGradientBoostingRegressor
                Xtr = np.vstack([_gbm_features(r, eng) for r in closed])
                ytr = np.concatenate([np.log1p(r["realized"]) - np.log1p(r["backbone"]) for r in closed])
                mdl = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                                    min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
                pred = mdl.predict(_gbm_features(rec, eng))
                fc["gbm"] = np.clip(np.expm1(np.log1p(rec["backbone"]) + pred), 0, None)
            else:
                fc["gbm"] = rec["backbone"]
        for mth in methods:
            F = fc[mth]
            Fp = np.array([F[pn.pidx == j].sum() for j in range(len(pn.providers))])
            a = agg[mth]
            a["abs_m"] += np.abs(F - A).sum()
            a["abs_p"] += np.abs(Fp - rec["P_real"]).sum()
            a["abs_t"] += abs(F.sum() - A.sum())
            a["bias"] += (F - A).sum()
            a["act"] += A.sum()
            a["naive"] += np.abs(prev - A).sum()
            a["loss"].append(np.abs(F - A).sum())
        F = fc["framework"]
        ok = F > 0
        errs["model"].append((np.log(np.clip(A[ok] / F[ok], 0.05, 20)), F[ok]))
        Fp = np.array([F[pn.pidx == j].sum() for j in range(len(pn.providers))])
        okp = Fp > 0
        errs["provider"].append((np.log(np.clip(rec["P_real"][okp] / Fp[okp], 0.05, 20)), Fp[okp]))
        if F.sum() > 0:
            past = errs["total"]
            if len(past) >= 8:
                lo, hi = np.quantile(past, 0.1), np.quantile(past, 0.9)
                cover[1] += 1
                cover[0] += int(F.sum() * math.exp(lo) <= A.sum() <= F.sum() * math.exp(hi))
            errs["total"].append(math.log(max(A.sum(), 1) / F.sum()))
        used += 1

    def band(level):
        if level == "total":
            v = np.array(errs["total"])
            if len(v) >= 8:
                return float(np.quantile(v, 0.1)), float(np.quantile(v, 0.9))
        elif sum(len(e[0]) for e in errs[level]) >= 20:
            vals = np.concatenate([e[0] for e in errs[level]])
            wts = np.concatenate([e[1] for e in errs[level]])
            return _weighted_quantile(vals, wts, 0.1), _weighted_quantile(vals, wts, 0.9)
        spread = 0.25 * math.sqrt(max(Hd, 7) / 28)
        return math.log(1 - min(spread, 0.8)), math.log(1 + spread)

    # comparison table
    rows = []
    h_steps = max(1, int(math.ceil(Hd / 7)))
    for mth in methods:
        a = agg[mth]
        if not a["act"]:
            continue
        p = None if mth == "recent_level" else diebold_mariano(np.array(a["loss"]),
                                                              np.array(agg["recent_level"]["loss"]), h_steps)
        rows.append({"method": METHOD_LABELS[mth], "key": mth,
                     "error_per_model_wape": a["abs_m"] / a["act"],
                     "error_per_provider_wape": a["abs_p"] / a["act"],
                     "error_on_total": a["abs_t"] / a["act"],
                     "mase": a["abs_m"] / a["naive"] if a["naive"] else np.nan,
                     "bias": a["bias"] / a["act"],
                     "p_value_vs_recent_level": p})
    comparison = pd.DataFrame(rows)
    if len(comparison):
        comparison = comparison.sort_values("error_per_model_wape").reset_index(drop=True)
        comparison["rank"] = np.arange(1, len(comparison) + 1)

    # stage table: what happened next to models in each stage (paper, Table 4 discussion)
    stage_rows = []
    cur_stage = eng.stage_at(pn.n)
    last28 = pn.X[:, max(0, pn.n - eng.L28):].sum(axis=1)
    for s in STAGES:
        ratio_num = ratio_den = 0.0
        below = n_obs = 0
        for rec in records:
            t = rec["t"]
            if t + eng.L28 > pn.n:
                continue
            hist = pn.X[:, t - eng.L28:t].sum(axis=1)
            nxt = pn.X[:, t:t + eng.L28].sum(axis=1)
            msk = (rec["stage"] == s) & (hist > 0)
            ratio_num += nxt[msk].sum(); ratio_den += hist[msk].sum()
            below += int((nxt[msk] < 0.5 * hist[msk]).sum()); n_obs += int(msk.sum())
        stage_rows.append({"stage": STAGE_LABELS[s], "models_now": int((cur_stage == s).sum()),
                           "share_of_volume_now": last28[cur_stage == s].sum() / max(last28.sum(), 1),
                           "next_28d_vs_history": ratio_num / ratio_den if ratio_den else np.nan,
                           "share_falling_below_half": below / n_obs if n_obs else np.nan,
                           "observations": n_obs})
    stages = pd.DataFrame(stage_rows)

    # live forecast
    t_now = pn.n
    inp = eng.inputs(t_now)
    prm = eng.learn(records, t_now, overrides) if eng.layers_on else None
    out = eng.forecast(inp, prm)
    if not eng.layers_on:
        notes.append("Horizon under 14 days: the recent level alone is used, as in the paper.")
    if len(records) < 8:
        notes.append("Short history: stage rules and the growth factor fall back toward neutral values. "
                     "Six months or more of daily data gives better estimates.")
    if Hd > TESTED_MAX_DAYS:
        notes.append(f"A {Hd}-day horizon extends beyond the 7 to 56 days evaluated in the paper. The method "
                     "runs the same way; the backtest table above shows how it does on your history at this horizon.")
    if pn.period_days != 1:
        notes.append(f"Data is {'weekly' if pn.period_days == 7 else 'monthly'}; lifecycle rules use the "
                     "nearest whole periods.")

    price = np.full(len(pn.keys), np.nan)
    if prices is not None and len(prices):
        pmap = dict(zip(prices["model"].astype(str), prices["price_per_million"].astype(float)))
        price = np.array([pmap.get(m, np.nan) for _, m in pn.keys])
    if pn.cost is not None:
        start = pn.dates[max(0, pn.n - eng.L28)]
        c = pn.cost.reset_index()
        c = c[c["date"] >= start].groupby(["provider", "model"])["cost"].sum()
        tok = pn.X[:, max(0, pn.n - eng.L28):].sum(axis=1)
        for i, key in enumerate(pn.keys):
            if np.isnan(price[i]) and key in c.index and tok[i] > 0:
                price[i] = c[key] / tok[i] * 1e6

    lo_m, hi_m = band("model")
    lo_p, hi_p = band("provider")
    lo_t, hi_t = band("total")
    models = pd.DataFrame({
        "provider": [p for p, _ in pn.keys], "model": [m for _, m in pn.keys],
        "stage": [STAGE_LABELS[s] for s in inp["stage"]],
        "backbone": inp["backbone"], "level_adjustment": out["level"],
        "replacement": out["replacement"], "expansion": out["expansion"], "forecast": out["final"],
        "low": np.minimum(out["final"], out["final"] * math.exp(lo_m)),
        "high": np.maximum(out["final"], out["final"] * math.exp(hi_m)),
        "price_per_million": price,
    })
    models["change_vs_recent_pct"] = np.where(models["backbone"] > 0,
                                             (models["forecast"] / models["backbone"] - 1) * 100, np.nan)
    if np.isfinite(price).any():
        for col in ("forecast", "low", "high"):
            models[f"spend_{col}"] = models[col] * models["price_per_million"] / 1e6
    models = models[(models["forecast"] > 0) | (models["backbone"] > 0)]
    models = models.sort_values("forecast", ascending=False).reset_index(drop=True)

    aggc = {c: "sum" for c in ["backbone", "level_adjustment", "replacement", "expansion", "forecast"]}
    if "spend_forecast" in models:
        aggc["spend_forecast"] = "sum"
    providers = models.groupby("provider", as_index=False).agg(aggc)
    providers["low"] = providers["forecast"] * min(1.0, math.exp(lo_p))
    providers["high"] = providers["forecast"] * max(1.0, math.exp(hi_p))
    providers["share_pct"] = providers["forecast"] / max(providers["forecast"].sum(), 1) * 100
    providers = providers.sort_values("forecast", ascending=False).reset_index(drop=True)

    total = {
        "horizon_days": Hd,
        "forecast_start": str((pn.dates[-1] + pd.Timedelta(days=pn.period_days)).date()),
        "tokens_forecast": float(models["forecast"].sum()),
        "tokens_low": float(models["forecast"].sum() * min(1.0, math.exp(lo_t))),
        "tokens_high": float(models["forecast"].sum() * max(1.0, math.exp(hi_t))),
        "tokens_recent_level": float(models["backbone"].sum()),
        "replacement_moved": float(models["replacement"].clip(lower=0).sum()),
        "expansion_added": float(models["expansion"].sum()),
        "fading_models": models.loc[models["stage"] == "Fading", "model"].tolist()[:10],
        "ramping_models": models.loc[models["stage"].isin(["Ramping", "New", "Young"]), "model"].tolist()[:10],
    }
    if "spend_forecast" in models:
        priced = models["price_per_million"].notna()
        total["spend_forecast"] = float(models.loc[priced, "spend_forecast"].sum())
        total["spend_low"] = total["spend_forecast"] * min(1.0, math.exp(lo_t))
        total["spend_high"] = total["spend_forecast"] * max(1.0, math.exp(hi_t))
        total["spend_coverage_pct"] = float(models.loc[priced, "forecast"].sum() /
                                            max(models["forecast"].sum(), 1) * 100)

    accuracy = {"backtest_origins": used, "horizon_days": Hd,
                "range_coverage": cover[0] / cover[1] if cover[1] else None, "range_target": 0.8}
    if len(comparison):
        best = comparison.iloc[0]
        fw = comparison[comparison["key"] == "framework"].iloc[0]
        avg = comparison[comparison["key"] == "avg28"].iloc[0]
        accuracy.update({"best_method": best["method"], "framework_rank": int(fw["rank"]),
                         "methods_compared": len(comparison),
                         "wape_framework_model": fw["error_per_model_wape"],
                         "wape_avg28_model": avg["error_per_model_wape"],
                         "error_cut_vs_avg28_pct": (1 - fw["error_per_model_wape"] / avg["error_per_model_wape"]) * 100})
    params = {"horizon_days": Hd, "period_days": pn.period_days, "layers_on": eng.layers_on,
              "history_periods": pn.n, "providers": len(pn.providers), "models": len(pn.keys)}
    if prm:
        params.update(prm)
    hist = pd.DataFrame({"date": pn.dates, "tokens": pn.X.sum(axis=0)})
    return ForecastResult(models, providers, total, params, accuracy, comparison, stages, notes, hist)
