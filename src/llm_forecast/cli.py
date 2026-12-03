"""Command line.

  llm-forecast demo                      see it work on bundled sample data
  llm-forecast check FILE                see how your file was read
  llm-forecast run FILE --next 8w        forecast tokens and spend, compare methods, show segments
  llm-forecast price-check               test whether your pricing keeps its margin at that usage
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from importlib import resources

import pandas as pd

from . import __version__
from .forecast import forecast_tokens, parse_horizon
from .price import PLANS, Plan, run_price_check
from .readers import describe, load_tokens, parse_mapping
from .report import accuracy_line, fmt_money, fmt_tokens, pct, write_forecast, write_price_check
from .segments import account_segments

SAMPLE = "sample_usage_log.csv.gz"


def _data(name: str) -> str:
    return str(resources.files("llm_forecast") / "data" / name)


def _print_paths(paths):
    for k, v in paths.items():
        print(f"  {k:<17} {v}")


def _print_forecast(res):
    t, a = res.total, res.accuracy
    print(f"\nNext {t['horizon_days']} days from {t['forecast_start']}")
    print(f"  Tokens   {fmt_tokens(t['tokens_forecast'])}  (range {fmt_tokens(t['tokens_low'])} to {fmt_tokens(t['tokens_high'])})")
    if "spend_forecast" in t:
        print(f"  Spend    {fmt_money(t['spend_forecast'])}  (range {fmt_money(t['spend_low'])} to {fmt_money(t['spend_high'])})")
    print(f"  Replacement moves {fmt_tokens(t['replacement_moved'])}; expansion adds {fmt_tokens(t['expansion_added'])}")
    if t["fading_models"]:
        print(f"  Fading: {', '.join(t['fading_models'][:5])}")
    if t["ramping_models"]:
        print(f"  New or ramping: {', '.join(t['ramping_models'][:5])}")
    if len(res.comparison):
        print(f"\nMethod comparison on your history ({a['backtest_origins']} forecast dates, lower is better)")
        print(f"  {'Method':<40} {'per model':>10} {'per provider':>13} {'on total':>9} {'bias':>7}")
        for r in res.comparison.itertuples():
            mark = " <" if r.key == "framework" else ""
            print(f"  {r.method:<40} {pct(r.error_per_model_wape, 1):>10} {pct(r.error_per_provider_wape, 1):>13} "
                  f"{pct(r.error_on_total, 1):>9} {r.bias * 100:>+6.1f}%{mark}")
        print(f"  {accuracy_line(a)}")
    st = res.stages[res.stages["models_now"] > 0]
    if len(st):
        print("\nModel stages now: " + ", ".join(f"{r.stage} {r.models_now}" for r in st.itertuples()))
    acc = res.accounts
    if isinstance(acc, dict) and "table" in acc:
        print(f"Account segments now ({acc['accounts']} accounts): " +
              ", ".join(f"{k} {v}" for k, v in acc["counts_now"].items() if v))
        if acc["declining_now"]:
            print(f"  Declining: {', '.join(acc['declining_now'][:5])}")
    for n in res.notes:
        print(f"  Note: {n}")


def _load(args):
    return load_tokens(args.data, source=args.source, mapping=parse_mapping(args.map), freq=args.freq)


def cmd_check(args):
    print(describe(_load(args)))


def _run_forecast(df, args, label=""):
    prices = pd.read_csv(args.prices) if getattr(args, "prices", None) else None
    res = forecast_tokens(df, args.next, growth=getattr(args, "growth", None),
                          launch_lift=getattr(args, "launch_lift", None),
                          launch_prob=getattr(args, "launch_prob", None), prices=prices,
                          compare=not getattr(args, "no_compare", False),
                          with_ml=getattr(args, "with_ml", False))
    if not getattr(args, "no_accounts", False) and getattr(args, "freq", "D") == "D":
        res.accounts = account_segments(df, min(res.total["horizon_days"], 28))
    paths = write_forecast(res, args.out, label or getattr(args, "label", "") or "")
    _print_forecast(res)
    print("\nFiles:")
    _print_paths(paths)
    print("\nUseful? A star at github.com/azc21086/llm-forecast helps others find it. "
          "Citation: llm-forecast cite")
    return res


def cmd_run(args):
    _run_forecast(_load(args), args)


# ----------------------------------------------------------------------------- price-check

def _ask(prompt: str, default=None, cast=float, interactive=True, lo=None, hi=None):
    if not interactive:
        if default is None:
            raise ValueError(f"Missing value: {prompt}. Pass it as an option.")
        return default
    hint = f" [{default}]" if default is not None else ""
    while True:
        try:
            raw = input(f"{prompt}{hint}: ").strip()
        except EOFError:
            raw = ""
        if not raw and default is not None:
            return default
        try:
            val = cast(raw.replace("$", "").replace(",", "").replace("%", "")) if cast else raw
        except ValueError:
            print("  Please enter a number.")
            continue
        if cast and ((lo is not None and val < lo) or (hi is not None and val > hi)):
            print(f"  Please enter a value between {lo} and {hi}.")
            continue
        return val


def cmd_price_check(args):
    interactive = sys.stdin.isatty() and not args.yes
    fc = None
    src = args.from_forecast
    if src and os.path.exists(os.path.join(src, "summary.json")):
        with open(os.path.join(src, "summary.json")) as f:
            fc = json.load(f)
        print(f"Using your token forecast from {src}")
    elif src:
        print(f"No forecast found in {src}; you will enter usage directly.")

    kind = args.plan
    if kind is None:
        if not interactive:
            raise ValueError("Missing --plan (seat, credits, usage or commit).")
        print("How do you charge?  1) per seat  2) credits with an allowance  3) pay per use  4) commit")
        kind = {"1": "seat", "2": "credits", "3": "usage", "4": "commit"}.get(
            _ask("Choose 1-4", "1", cast=str), "seat")
    unit = {"seat": "seat", "credits": "pack", "usage": "customer", "commit": "contract"}[kind]
    price = args.price if args.price is not None else (
        0.0 if kind == "usage" else _ask(f"Price per {unit} per month ($)", None, interactive=interactive, lo=0))
    included = args.included
    if kind in ("credits", "commit") and included is None:
        included = _ask(f"Tokens included per {unit} per month (millions)", None, interactive=interactive, lo=0)
    overage = args.overage
    if kind in ("credits", "commit", "usage") and overage is None:
        overage = _ask("Price per extra million tokens ($)" if kind != "usage" else "Price per million tokens ($)",
                       None, interactive=interactive, lo=0)
    cost_default = None
    if fc and fc["total"].get("spend_forecast"):
        cost_default = round(fc["total"]["spend_forecast"] / fc["total"]["tokens_forecast"] * 1e6, 4)
    cost = args.cost if args.cost is not None else _ask(
        "Your cost per million tokens ($)" + (" (from your forecast)" if cost_default else ""), cost_default,
        interactive=interactive, lo=0)
    if args.target_margin is not None:
        target = args.target_margin / 100 if args.target_margin > 1 else args.target_margin
    else:
        target = _ask("Target margin (%)", 30.0, interactive=interactive, lo=0, hi=95) / 100
    if not 0 <= target < 0.96:
        raise ValueError("Target margin must be between 0 and 95 percent.")

    if args.expected is not None:
        expected, source = args.expected, "entered"
        units = args.units or 0.0
    elif fc:
        units = args.units if args.units is not None else _ask(f"Paying {unit}s", None, interactive=interactive, lo=1)
        months = fc["total"]["horizon_days"] / 30.44
        expected = fc["total"]["tokens_forecast"] / months / max(units, 1) / 1e6
        source = f"token forecast for the next {fc['total']['horizon_days']} days, spread over {units:,.0f} {unit}s"
    else:
        units = args.units or 0.0
        expected = _ask(f"Expected tokens per {unit} per month (millions)", None, interactive=interactive)
        source = "entered"
    if interactive and args.heavy is None:
        args.heavy_multiple = _ask("Heavy users use how many times the average?", args.heavy_multiple,
                                   interactive=True, lo=1, hi=50)
    light = args.light if args.light is not None else expected * args.light_multiple
    heavy = args.heavy if args.heavy is not None else expected * args.heavy_multiple

    plan = Plan(kind=kind, price=float(price or 0), included=float(included) if included is not None else math.inf,
                overage=float(overage or 0), cost=float(cost), units=float(units or 0), target_margin=float(target))
    pc = run_price_check(plan, light, expected, heavy)
    print(f"\n{PLANS[kind]}: {pc.status}")
    print(f"  {pc.headline}")
    print(f"  Margin per {unit}: light {pc.margins['light']:.0f}%   expected {pc.margins['expected']:.0f}%   "
          f"heavy {pc.margins['heavy']:.0f}%")
    if math.isfinite(pc.break_even):
        print(f"  Break-even usage: {pc.break_even:,.2f}M tokens per {unit} per month "
              f"(heavy users: {heavy:,.2f}M)")
    print("\nOptions:")
    for i, o in enumerate(pc.options, 1):
        print(f"  {i}. {o}")
    paths = write_price_check(pc, args.out, args.label or "", source)
    print("\nFiles:")
    _print_paths(paths)


CITATION_TEXT = """Please cite the method if llm-forecast helps your work:

Chopra, A. (2026). Replacement and Expansion: Forecasting LLM Token Demand Under Rapid Model
Turnover. IEEE Access (under review). Companion code: https://doi.org/10.5281/zenodo.24575344

Chopra, A. (2026). llm-forecast (version {version}) [Software]. Zenodo.
https://doi.org/10.5281/zenodo.24765489

BibTeX:
@article{{chopra2026replacement,
  author  = {{Chopra, Ankit}},
  title   = {{Replacement and Expansion: Forecasting {{LLM}} Token Demand Under Rapid Model Turnover}},
  journal = {{IEEE Access (under review)}},
  year    = {{2026}}
}}
@software{{chopra2026llmforecast,
  author  = {{Chopra, Ankit}},
  title   = {{llm-forecast}},
  version = {{{version}}},
  year    = {{2026}},
  doi     = {{10.5281/zenodo.24765489}},
  url     = {{https://github.com/azc21086/llm-forecast}}
}}"""


def cmd_cite(args):
    print(CITATION_TEXT.format(version=__version__))


def cmd_demo(args):
    print(f"llm-forecast {__version__} demo on a bundled synthetic usage log (no real company data)\n")
    df = load_tokens(_data(SAMPLE))
    print(describe(df))
    args.out_forecast = os.path.join(args.out, "llm_forecast")
    ns = argparse.Namespace(next=args.next, out=args.out_forecast, freq="D", with_ml=False)
    res = _run_forecast(df, ns, "sample data")
    print("\n--- Price check on the sample: a $30 seat with unlimited use, 20,000 seats, 30% target margin ---")
    pc_args = argparse.Namespace(from_forecast=args.out_forecast, plan="seat", price=30.0, included=None,
                                 overage=None, cost=None, units=20000.0, target_margin=0.30, expected=None,
                                 light=None, heavy=None, light_multiple=0.5, heavy_multiple=2.0,
                                 yes=True, out=os.path.join(args.out, "price_check"), label="sample data")
    cmd_price_check(pc_args)
    print("\nNext, on your own data:\n  llm-forecast check my_usage_export.csv\n"
          "  llm-forecast run my_usage_export.csv --next 8w\n  llm-forecast price-check")


def _data_args(p):
    p.add_argument("data", nargs="+", help="usage file(s), a folder or a pattern (CSV, CSV.GZ, Excel, Parquet, JSON)")
    p.add_argument("--source", default="auto",
                   choices=["auto", "openai", "anthropic", "openrouter", "litellm", "langfuse", "focus", "generic"],
                   help="format of the export (detected automatically)")
    p.add_argument("--map", help="name your columns, e.g. date=usage_day,model=engine,tokens=units,account=team")
    p.add_argument("--freq", default="D", choices=["D", "W", "MS"], help="daily (default), weekly or monthly")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="llm-forecast", description=(
        "Forecast LLM tokens and spend through model turnover, compare against standard methods on your own "
        "history, and check whether your pricing keeps its margin."))
    ap.add_argument("--version", action="version", version=f"llm-forecast {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="see it work on bundled sample data")
    d.add_argument("--next", default="28d", help="how far ahead, e.g. 30d, 8w, 3m (default 28d)")
    d.add_argument("--out", default="results")
    d.set_defaults(func=cmd_demo)

    c = sub.add_parser("check", help="see how your file was read, without forecasting")
    _data_args(c)
    c.set_defaults(func=cmd_check)

    r = sub.add_parser("run", help="forecast tokens and spend, compare methods, show stages and segments")
    _data_args(r)
    r.add_argument("--next", "--horizon", dest="next", default="28d", help="how far ahead, e.g. 30d, 8w, 3m (default 28d)")
    r.add_argument("--prices", help="optional CSV with model, price_per_million, for a spend forecast")
    r.add_argument("--growth", type=float, help="set the growth factor over the horizon yourself, e.g. 1.05")
    r.add_argument("--launch-lift", type=float, help="set the net lift from a launch yourself, e.g. 1.2")
    r.add_argument("--launch-prob", type=float, help="chance of a launch in the window: 1 if announced, 0 if none")
    r.add_argument("--no-compare", action="store_true", help="skip Holt-Winters and the linear trend")
    r.add_argument("--with-ml", action="store_true", help="also compare gradient boosting (needs scikit-learn)")
    r.add_argument("--no-accounts", action="store_true", help="skip account segments")
    r.add_argument("--out", default="results/llm_forecast")
    r.add_argument("--label", help="label printed on the report and card")
    r.set_defaults(func=cmd_run)

    ct = sub.add_parser("cite", help="print the citation (plain text and BibTeX)")
    ct.set_defaults(func=cmd_cite)

    pc = sub.add_parser("price-check", help="test whether your pricing keeps its margin at forecast usage")
    pc.add_argument("--from", dest="from_forecast", default="results/llm_forecast",
                    help="folder of a run to take usage and cost from (default results/llm_forecast)")
    pc.add_argument("--plan", choices=list(PLANS), help="seat, credits, usage or commit")
    pc.add_argument("--price", type=float, help="price per seat, pack or contract per month ($)")
    pc.add_argument("--included", type=float, help="millions of tokens included per seat, pack or contract per month")
    pc.add_argument("--overage", type=float, help="price per extra million tokens ($), or the usage price")
    pc.add_argument("--cost", type=float, help="your cost per million tokens ($)")
    pc.add_argument("--units", type=float, help="paying seats, packs or contracts")
    pc.add_argument("--target-margin", type=float, help="e.g. 0.3 for 30 percent")
    pc.add_argument("--expected", type=float, help="expected millions of tokens per unit per month")
    pc.add_argument("--light", type=float, help="light usage, millions of tokens per unit per month")
    pc.add_argument("--heavy", type=float, help="heavy usage, millions of tokens per unit per month")
    pc.add_argument("--light-multiple", type=float, default=0.5, help="light user as a multiple of expected (default 0.5)")
    pc.add_argument("--heavy-multiple", type=float, default=2.0, help="heavy user as a multiple of expected (default 2.0)")
    pc.add_argument("--yes", action="store_true", help="do not ask questions; use options and defaults only")
    pc.add_argument("--out", default="results/price_check")
    pc.add_argument("--label")
    pc.set_defaults(func=cmd_price_check)

    args = ap.parse_args(argv)
    if hasattr(args, "next"):
        parse_horizon(args.next)
    try:
        args.func(args)
    except (KeyError, ValueError, FileNotFoundError) as e:
        print(f"\nCould not run: {e}", file=sys.stderr)
        print("Tip: 'llm-forecast check <file>' shows how your columns were read; add --map if one was missed.",
              file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
