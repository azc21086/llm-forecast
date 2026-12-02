"""Write results: CSV tables, summary.json for agents and scripts, report.md for people, a
chart and a shareable result card."""

from __future__ import annotations

import json
import math
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import __version__

REPO = "github.com/azc21086/llm-forecast"
METHOD = "Replacement and Expansion (Chopra)"
INK, PAPER, TEAL, AMBER, MUTED = "#13203A", "#F6F4EE", "#1F7A8C", "#B7701C", "#4A5568"


def fmt_tokens(x: float) -> str:
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= div:
            return f"{x / div:,.2f}{unit}"
    return f"{x:,.0f}"


def fmt_money(x: float) -> str:
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= div:
            return f"${x / div:,.2f}{unit}"
    return f"${x:,.2f}"


def pct(v, digits=0) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return f"{v * 100:.{digits}f}%"


def accuracy_line(a: Dict) -> str:
    if not a.get("backtest_origins") or "error_cut_vs_avg28_pct" not in a:
        return "Not enough history for a backtest yet."
    cut = a["error_cut_vs_avg28_pct"]
    rank = a.get("framework_rank")
    word = f"{cut:.0f}% less error" if cut >= 0 else f"{-cut:.0f}% more error"
    return (f"Backtest on this data: {word} than a 28-day average; ranked {rank} of "
            f"{a['methods_compared']} methods per model")


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if math.isnan(v) else ("inf" if math.isinf(v) else round(v, 6))
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def _tx(s) -> str:
    return str(s).replace("$", r"\$")


# ============================================================================ forecast

def write_forecast(res, out_dir: str, label: str = "") -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    res.models.to_csv(p := os.path.join(out_dir, "forecast_models.csv"), index=False); paths["models"] = p
    res.providers.to_csv(p := os.path.join(out_dir, "forecast_providers.csv"), index=False); paths["providers"] = p
    res.comparison.to_csv(p := os.path.join(out_dir, "method_comparison.csv"), index=False); paths["comparison"] = p
    res.stages.to_csv(p := os.path.join(out_dir, "model_stages.csv"), index=False); paths["stages"] = p
    acc = res.accounts if isinstance(res.accounts, dict) and "table" in res.accounts else None
    if acc:
        acc["table"].to_csv(p := os.path.join(out_dir, "account_segments.csv"), index=False); paths["account_segments"] = p
        acc["current"].to_csv(p := os.path.join(out_dir, "accounts_now.csv"), index=False); paths["accounts_now"] = p
    summary = {"tool": "llm-forecast", "version": __version__, "method": METHOD,
               "total": res.total, "accuracy": res.accuracy, "parameters": res.params, "notes": res.notes,
               "method_comparison": res.comparison.to_dict("records"), "model_stages": res.stages.to_dict("records"),
               "top_models": res.models.head(15).to_dict("records"), "providers": res.providers.to_dict("records")}
    if acc:
        summary["account_segments"] = {"table": acc["table"].to_dict("records"), "counts_now": acc["counts_now"],
                                       "rule_check": acc["rule_check"], "declining_now": acc["declining_now"],
                                       "ramping_now": acc["ramping_now"]}
    with open(p := os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(_clean(summary), f, indent=2, default=str)
    paths["summary"] = p
    paths["report"] = _forecast_md(res, out_dir, label)
    plt = _plt()
    if plt:
        paths["chart"] = _forecast_chart(plt, res, out_dir)
        paths["card"] = _forecast_card(plt, res, out_dir, label)
    return paths


def _forecast_md(res, out_dir, label) -> str:
    t, a, p = res.total, res.accuracy, res.params
    L = [f"# LLM token forecast: next {t['horizon_days']} days{(' (' + label + ')') if label else ''}", "",
         f"Forecast from {t['forecast_start']}.", "",
         "| | Low | Expected | High |", "|---|---|---|---|",
         f"| Tokens | {fmt_tokens(t['tokens_low'])} | **{fmt_tokens(t['tokens_forecast'])}** | {fmt_tokens(t['tokens_high'])} |"]
    if "spend_forecast" in t:
        L.append(f"| Spend | {fmt_money(t['spend_low'])} | **{fmt_money(t['spend_forecast'])}** | {fmt_money(t['spend_high'])} |")
    L += ["", "## How the forecast is built", "",
          f"- **Recent level** (last full week, scaled): {fmt_tokens(t['tokens_recent_level'])}",
          f"- **Replacement:** {fmt_tokens(t['replacement_moved'])} moves from fading models to their siblings",
          f"- **Expansion:** {fmt_tokens(t['expansion_added'])} added for growth and launches "
          f"(growth g = {p.get('growth_g', 1):.3f}, {p.get('growth_source', 'n/a')}; launch lift u = "
          f"{p.get('launch_lift_u', 1):.2f}, {p.get('launch_lift_source', 'n/a')}; launch chance "
          f"{p.get('launch_prob_rho', 0):.0%}, {p.get('launch_prob_source', 'n/a')})", ""]
    if t["fading_models"]:
        L.append(f"**Fading:** {', '.join(t['fading_models'])}  ")
    if t["ramping_models"]:
        L.append(f"**New, young or ramping:** {', '.join(t['ramping_models'])}")

    if len(res.comparison):
        L += ["", "## How it compares with other methods on your history", "",
              f"Rolling backtest over {a['backtest_origins']} forecast dates. Each method forecast the next "
              f"{t['horizon_days']} days using only the data available on that date, and was scored against what "
              "actually happened. Lower error is better.", "",
              "| Rank | Method | Error per model (WAPE) | Error per provider | Error on total | MASE | Bias | p-value vs recent level |",
              "|---|---|---|---|---|---|---|---|"]
        for r in res.comparison.itertuples():
            pv = "" if r.p_value_vs_recent_level is None or (isinstance(r.p_value_vs_recent_level, float)
                                                             and not math.isfinite(r.p_value_vs_recent_level)) else f"{r.p_value_vs_recent_level:.3f}"
            name = f"**{r.method}**" if r.key == "framework" else r.method
            L.append(f"| {r.rank} | {name} | {pct(r.error_per_model_wape, 1)} | {pct(r.error_per_provider_wape, 1)} | "
                     f"{pct(r.error_on_total, 1)} | {r.mase:.2f} | {r.bias * 100:+.1f}% | {pv} |")
        cov = a.get("range_coverage")
        L += ["", f"Best per model: **{a['best_method']}**. {accuracy_line(a)}.",
              "", "- **WAPE:** absolute error divided by actual volume, the standard for volumes.",
              "- **MASE:** error relative to repeating the previous window; below 1.00 beats that naive rule.",
              "- **Bias:** positive means forecasts ran high.",
              "- **p-value:** Diebold-Mariano test with the small-sample correction, as in the paper; below 0.05 means the "
              "difference from the recent level is unlikely to be noise."]
        if cov is not None:
            L.append(f"- **Range:** actual totals fell inside the forecast range on {pct(cov)} of past dates "
                     f"(target about 80%).")

    if len(res.stages):
        L += ["", "## Model lifecycle stages", "",
              "Stage rules from the paper (Table 4). The last two columns show what actually happened over the next "
              "28 days to models in each stage, on your history.", "",
              "| Stage | Models now | Share of volume now | Next 28 days vs previous 28 | Share that fell below half |",
              "|---|---|---|---|---|"]
        for r in res.stages.itertuples():
            ratio = "n/a" if not math.isfinite(r.next_28d_vs_history) else f"{r.next_28d_vs_history:.2f}x"
            L.append(f"| {r.stage} | {r.models_now} | {pct(r.share_of_volume_now)} | {ratio} | "
                     f"{pct(r.share_falling_below_half)} |")
        L.append("\nNew models show a high ratio because their previous 28 days include days before launch, "
                 "as the paper notes.")

    acc = res.accounts if isinstance(res.accounts, dict) else None
    if acc and "table" in acc:
        rc = acc["rule_check"]
        L += ["", "## Account segments", "",
              f"{acc['accounts']} accounts (teams, projects, keys or users). Segments use the paper's 28-day features "
              "(scale, activity, volatility, trend, peak-day share) for accounts active on at least 14 of the last "
              "28 days. The paper fitted clusters; this tool uses fixed rules with the same five labels.", "",
              "| Segment | Accounts now | Share of accounts | Share of volume | Next 28 days vs previous 28 | Share that fell below half | Error: 28-day average | Error: recent level |",
              "|---|---|---|---|---|---|---|---|"]
        for r in acc["table"].itertuples():
            ratio = "n/a" if not math.isfinite(r.next_28d_vs_history) else f"{r.next_28d_vs_history:.2f}x"
            L.append(f"| {r.segment} | {acc['counts_now'].get(r.segment, 0)} | {pct(r.share_of_accounts)} | "
                     f"{pct(r.share_of_volume)} | {ratio} | {pct(r.share_falling_below_half)} | "
                     f"{pct(r.error_28d_avg, 1)} | {pct(r.error_recent_level, 1)} |")
        L += ["", f"Forecast rule that worked best for accounts on your history: **{rc.get('best_rule', 'n/a')}** "
              f"(28-day average {pct(rc['error_28d_avg_all'], 1)}, recent level {pct(rc['error_recent_level_all'], 1)}, "
              f"recent level for declining accounts only {pct(rc['error_switch_declining_to_recent'], 1)})."]
        if acc["declining_now"]:
            L.append(f"\n**Declining now:** {', '.join(acc['declining_now'])}")
        if acc["ramping_now"]:
            L.append(f"\n**Ramping now:** {', '.join(acc['ramping_now'])}")
    elif acc and "note" in acc:
        L += ["", "## Account segments", "", acc["note"]]

    L += ["", "## Models", "", "| Provider | Model | Stage | Expected | Low | High | Change vs recent |",
          "|---|---|---|---|---|---|---|"]
    for r in res.models.head(30).itertuples():
        ch = f"{r.change_vs_recent_pct:+.0f}%" if pd.notna(r.change_vs_recent_pct) else "new"
        L.append(f"| {r.provider} | {r.model} | {r.stage} | {fmt_tokens(r.forecast)} | {fmt_tokens(r.low)} | "
                 f"{fmt_tokens(r.high)} | {ch} |")
    if res.notes:
        L += ["", "## Notes", ""] + [f"- {n}" for n in res.notes]
    L += ["", "---", f"Made with llm-forecast {__version__} ({REPO}). Method: {METHOD}, IEEE Access (under review); "
          "please cite if you use it."]
    path = os.path.join(out_dir, "report.md")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return path


def _forecast_chart(plt, res, out_dir) -> str:
    h = res.history.tail(180)
    t = res.total
    per = res.params["period_days"]
    n = max(1, int(round(t["horizon_days"] / per)))
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    ax.plot(h["date"], h["tokens"], color=INK, lw=1.3, label="Actual tokens per period")
    start = h["date"].iloc[-1]
    xs = pd.date_range(start + pd.Timedelta(days=per), periods=n, freq=f"{per}D")
    ax.fill_between(xs, t["tokens_low"] / n, t["tokens_high"] / n, color=TEAL, alpha=0.25, label="Forecast range")
    ax.plot(xs, [t["tokens_forecast"] / n] * n, color=TEAL, lw=2.2, ls="--", label="Forecast (average per period)")
    ax.set_title(f"Tokens: history and next {t['horizon_days']} days", loc="left", color=INK, fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_tokens(v)))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    path = os.path.join(out_dir, "chart.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _card_base(plt, title, method=METHOD):
    fig = plt.figure(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(INK)
    fig.text(0.05, 0.88, _tx(title), color="#7FC8D6", fontsize=12, weight="bold")
    fig.text(0.05, 0.05, f"llm-forecast  |  {REPO}  |  {method}", color="#AEBBCB", fontsize=7)
    return fig


def _forecast_card(plt, res, out_dir, label) -> str:
    t, a = res.total, res.accuracy
    fig = _card_base(plt, f"LLM TOKEN FORECAST, NEXT {t['horizon_days']} DAYS" + (f"  ({label})" if label else ""))
    big = fmt_money(t["spend_forecast"]) if "spend_forecast" in t else fmt_tokens(t["tokens_forecast"]) + " tokens"
    rng = (f"range {fmt_money(t['spend_low'])} to {fmt_money(t['spend_high'])}" if "spend_forecast" in t
           else f"range {fmt_tokens(t['tokens_low'])} to {fmt_tokens(t['tokens_high'])}")
    fig.text(0.05, 0.66, _tx(big), color=PAPER, fontsize=34, weight="bold")
    fig.text(0.05, 0.57, _tx(rng + (f"  |  {fmt_tokens(t['tokens_forecast'])} tokens" if "spend_forecast" in t else "")),
             color="#C9D3E0", fontsize=10)
    fade = ", ".join(m.split("/")[-1] for m in t["fading_models"][:3]) or "none"
    ramp = ", ".join(m.split("/")[-1] for m in t["ramping_models"][:3]) or "none"
    fig.text(0.05, 0.45, "Fading:", color="#E3A857", fontsize=10, weight="bold")
    fig.text(0.19, 0.45, _tx(fade), color=PAPER, fontsize=10)
    fig.text(0.05, 0.37, "New / ramping:", color="#7FC8D6", fontsize=10, weight="bold")
    fig.text(0.24, 0.37, _tx(ramp), color=PAPER, fontsize=10)
    fig.text(0.05, 0.20, _tx(accuracy_line(a)), color=PAPER, fontsize=9)
    path = os.path.join(out_dir, "card.png")
    fig.savefig(path, facecolor=INK)
    plt.close(fig)
    return path


# ============================================================================ price check

def write_price_check(pc, out_dir: str, label: str = "", source: str = "") -> Dict[str, str]:
    from .price import PLANS
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    p = pc.plan
    data = {"tool": "llm-forecast", "version": __version__, "step": "price_check",
            "method": "Alignment test (level test and metric test), usage-based forecasting and decision method (Chopra)",
            "plan": {"type": PLANS[p.kind], "price_per_unit_month": p.price,
                     "included_m_tokens_per_unit": p.included, "overage_per_m_tokens": p.overage,
                     "cost_per_m_tokens": p.cost, "billed_units": p.units, "target_margin": p.target_margin},
            "usage_m_tokens_per_unit_month": pc.usage, "usage_source": source,
            "margin_pct": pc.margins, "status": pc.status, "level_test": pc.level_test,
            "metric_test": pc.metric_test, "headline": pc.headline, "options": pc.options,
            "break_even_m_tokens_per_unit": pc.break_even, "numbers": pc.numbers}
    if p.units:
        data["monthly_totals_expected"] = {
            "revenue": _rev_total(pc, "expected"), "cost": pc.usage["expected"] * p.cost * p.units}
    with open(f := os.path.join(out_dir, "price_check.json"), "w") as fh:
        json.dump(_clean(data), fh, indent=2)
    paths["summary"] = f
    L = [f"# Price check{(' (' + label + ')') if label else ''}", "",
         f"**{pc.status}.** {pc.headline}", "",
         f"Plan: {PLANS[p.kind]}. Usage per billed unit per month ({source or 'entered'}): light "
         f"{pc.usage['light']:,.2f}M, expected {pc.usage['expected']:,.2f}M, heavy {pc.usage['heavy']:,.2f}M tokens.", "",
         "| | Light | Expected | Heavy |", "|---|---|---|---|",
         "| Margin | " + " | ".join(f"{pc.margins[k]:.0f}%" if math.isfinite(pc.margins[k]) else "n/a"
                              for k in ("light", "expected", "heavy")) + " |", "",
         f"- Level test (price covers cost at expected usage): **{pc.level_test}**",
         f"- Metric test (revenue keeps up with cost as usage rises): **{pc.metric_test}**",
         f"- Break-even usage: " + (f"{pc.break_even:,.2f}M tokens per billed unit per month"
                                     if math.isfinite(pc.break_even) else "none; every extra token earns more than it costs"),
         "", "## Options", ""] + [f"{i}. {o}" for i, o in enumerate(pc.options, 1)]
    L += ["", "---", f"Made with llm-forecast {__version__} ({REPO}). The test checks the price metric against the "
          "cost driver; it does not set value-based prices or measure customer value."]
    with open(f := os.path.join(out_dir, "price_check.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    paths["report"] = f
    plt = _plt()
    if plt:
        colors = {"LEAK": "#E07A5F", "UNDERPRICED": "#E07A5F", "AT RISK": "#E3A857", "WATCH": "#E3A857",
                  "ALIGNED": "#7FC8D6"}
        fig = _card_base(plt, "PRICE CHECK" + (f"  ({label})" if label else ""), "Alignment test (Chopra)")
        fig.text(0.05, 0.68, pc.status, color=colors.get(pc.status, PAPER), fontsize=34, weight="bold")
        fig.text(0.05, 0.58, _tx(PLANS[p.kind]), color="#C9D3E0", fontsize=10)
        y = 0.46
        for k in ("light", "expected", "heavy"):
            m = pc.margins[k]
            fig.text(0.05, y, f"{k.capitalize()} usage", color="#AEBBCB", fontsize=10)
            fig.text(0.25, y, _tx(f"{pc.usage[k]:,.1f}M tokens"), color=PAPER, fontsize=10)
            fig.text(0.45, y, f"margin {m:.0f}%" if math.isfinite(m) else "margin n/a", color=PAPER, fontsize=10, weight="bold")
            y -= 0.07
        if pc.options and pc.status != "ALIGNED":
            fig.text(0.05, 0.17, _tx("First option: " + pc.options[0][:95] + ("..." if len(pc.options[0]) > 95 else "")),
                     color=PAPER, fontsize=8)
        fig.savefig(f := os.path.join(out_dir, "price_check_card.png"), facecolor=INK)
        plt.close(fig)
        paths["card"] = f
    return paths


def _rev_total(pc, k):
    from .price import revenue
    return revenue(pc.plan, pc.usage[k]) * pc.plan.units
