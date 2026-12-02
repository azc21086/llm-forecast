"""price-check: does your pricing keep its margin at the usage you are forecasting?

Runs the alignment test from the usage-based forecasting and decision method (Chopra):
  Level test  at expected usage, does price cover cost and reach the target margin?
  Metric test as usage rises to the heavy case, does billed revenue grow at least as fast as
              cost? If not, the price metric is not aligned with the cost driver and margin
              leaks as customers use more.
Then it turns the result into a decision, using the method's levers: bound the gap with an
allowance, redesign the metric, reprice, or hold and recheck when metered usage arrives.
All prices are per month; usage is in millions of tokens per billed unit (seat, pack or
contract) per month.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

PLANS = {"seat": "Per seat, unlimited use", "credits": "Credits or allowance with overage",
         "usage": "Pay per use", "commit": "Annual or monthly commit with overage"}


@dataclass
class Plan:
    kind: str                     # seat, credits, usage, commit
    price: float = 0.0            # per billed unit per month (seat, pack, contract)
    included: float = math.inf    # millions of tokens per billed unit per month
    overage: float = 0.0          # per million tokens beyond the allowance (or the usage price)
    cost: float = 0.0             # your cost per million tokens
    units: float = 0.0            # billed units: seats, packs or contracts
    target_margin: float = 0.30

    def normalised(self) -> "Plan":
        p = Plan(**self.__dict__)
        if p.kind == "seat":
            p.included, p.overage = math.inf, 0.0
        if p.kind == "usage":
            p.price, p.included = 0.0, 0.0
        return p


def revenue(plan: Plan, usage: float) -> float:
    """Monthly revenue per billed unit at a usage level (millions of tokens per unit)."""
    allowance = plan.included if math.isfinite(plan.included) else math.inf
    over = max(0.0, usage - allowance) if math.isfinite(allowance) else 0.0
    return plan.price + over * plan.overage


def margin_pct(plan: Plan, usage: float) -> float:
    r = revenue(plan, usage)
    c = usage * plan.cost
    return (r - c) / r * 100 if r > 0 else (-math.inf if c > 0 else math.nan)


def break_even(plan: Plan) -> float:
    """Usage per billed unit where margin reaches zero (inf if it never does)."""
    P, I, O, C = plan.price, plan.included, plan.overage, plan.cost
    if C <= 0:
        return math.inf
    if P > 0:
        x = P / C
        if not math.isfinite(I) or x <= I:
            return x
        return (P - I * O) / (C - O) if C > O else math.inf
    return math.inf if O >= C else 0.0


@dataclass
class PriceCheck:
    plan: Plan
    usage: Dict[str, float]
    margins: Dict[str, float]
    status: str
    level_test: str
    metric_test: str
    headline: str
    options: List[str]
    break_even: float
    numbers: Dict[str, float] = field(default_factory=dict)


def run_price_check(plan: Plan, light: float, expected: float, heavy: float) -> PriceCheck:
    p = plan.normalised()
    tm = p.target_margin
    usage = {"light": light, "expected": expected, "heavy": heavy}
    margins = {k: margin_pct(p, v) for k, v in usage.items()}
    d_use = heavy - expected
    d_rev = revenue(p, heavy) - revenue(p, expected)
    d_cost = d_use * p.cost
    level_ok = margins["expected"] >= 0
    metric_ok = d_rev >= d_cost - 1e-12
    heavy_ok = margins["heavy"] >= tm * 100
    expected_ok = margins["expected"] >= tm * 100
    if not level_ok:
        status = "UNDERPRICED"
    elif not metric_ok and not heavy_ok:
        status = "LEAK"
    elif not metric_ok:
        status = "WATCH"
    elif not (heavy_ok and expected_ok):
        status = "AT RISK"
    else:
        status = "ALIGNED"
    be = break_even(p)

    # quantified levers
    num = {}
    num["usage_at_target"] = p.price * (1 - tm) / p.cost if p.cost > 0 and p.price > 0 else math.nan
    num["overage_for_target"] = p.cost / (1 - tm) if p.cost > 0 else math.nan
    num["seat_price_for_target_at_heavy"] = heavy * p.cost / (1 - tm) if p.cost > 0 else math.nan
    if p.kind in ("credits", "commit") and math.isfinite(p.included):
        over = max(0.0, heavy - p.included)
        num["base_price_for_target_at_heavy"] = (heavy * p.cost / (1 - tm)) - over * p.overage
    if p.kind == "seat" and math.isfinite(num["usage_at_target"]) and heavy > 0:
        num["headroom_pct"] = (num["usage_at_target"] / heavy - 1) * 100
    per = d_rev / d_use if d_use > 0 else 0.0
    opts: List[str] = []
    if status == "ALIGNED":
        headline = (f"Pricing keeps up with usage: margin is {margins['expected']:.0f}% at expected usage and "
                    f"{margins['heavy']:.0f}% at heavy usage, at or above your {tm:.0%} target.")
        opts.append("Proceed. Recheck when metered usage arrives (during rollout) and again before renewal.")
    elif status == "WATCH":
        headline = (f"The price metric does not move with cost (each extra million tokens costs ${p.cost:,.2f} and "
                    f"earns ${per:,.2f}), but margin still holds {margins['heavy']:.0f}% at heavy usage. "
                    + (f"Heavy users can grow about {num['headroom_pct']:.0f}% more before margin drops below "
                       f"{tm:.0%}." if "headroom_pct" in num else ""))
        opts.append("Hold: keep pricing, and rerun this check when metered usage arrives and before renewal.")
        if p.kind == "seat":
            opts.append(f"Prepare to bound the gap if usage keeps rising: include about "
                        f"{num['usage_at_target']:,.1f}M tokens per seat, then charge ${num['overage_for_target']:,.2f} "
                        "per extra million.")
        else:
            opts.append(f"Prepare to raise the overage price to ${num['overage_for_target']:,.2f} per million tokens "
                        f"so each extra token keeps {tm:.0%} margin.")
    else:
        if status == "UNDERPRICED":
            headline = f"Price does not cover cost at expected usage (margin {margins['expected']:.0f}%)."
        elif status == "LEAK":
            headline = (f"Margin leaks as usage rises: each extra million tokens costs ${p.cost:,.2f} but "
                        f"earns ${per:,.2f}, so margin falls from {margins['expected']:.0f}% at expected usage to "
                        f"{margins['heavy']:.0f}% at heavy usage, below your {tm:.0%} target.")
        else:
            headline = (f"Billing keeps pace with cost, but margin ({margins['expected']:.0f}% expected, "
                        f"{margins['heavy']:.0f}% heavy) is below your {tm:.0%} target.")
        if p.kind == "seat":
            if math.isfinite(num["usage_at_target"]) and heavy > num["usage_at_target"]:
                opts.append(f"Bound the gap: include {num['usage_at_target']:,.1f}M tokens per seat, then charge "
                            f"${num['overage_for_target']:,.2f} per extra million (keeps {tm:.0%} or more on every extra token).")
            opts.append(f"Redesign the metric: move to credits or pay per use at ${num['overage_for_target']:,.2f} "
                        f"per million tokens.")
            if num["seat_price_for_target_at_heavy"] > p.price:
                opts.append(f"Reprice: a seat price of ${num['seat_price_for_target_at_heavy']:,.2f} holds {tm:.0%} "
                            f"margin at heavy usage (today ${p.price:,.2f}).")
        elif p.kind in ("credits", "commit"):
            if p.overage < num["overage_for_target"]:
                opts.append(f"Raise the overage price to ${num['overage_for_target']:,.2f} per million tokens "
                            f"(today ${p.overage:,.2f}), so each extra token keeps {tm:.0%} margin.")
            if math.isfinite(p.included) and math.isfinite(num["usage_at_target"]) and p.included > num["usage_at_target"]:
                opts.append(f"Bound the gap: cut the allowance to {num['usage_at_target']:,.1f}M tokens per "
                            f"{'pack' if p.kind == 'credits' else 'contract'} (today {p.included:,.1f}M).")
            if num.get("base_price_for_target_at_heavy", 0) > p.price:
                opts.append(f"Reprice: a base price of ${num['base_price_for_target_at_heavy']:,.2f} holds {tm:.0%} "
                            f"margin at heavy usage (today ${p.price:,.2f}).")
        else:
            opts.append(f"Reprice: charge ${num['overage_for_target']:,.2f} per million tokens "
                        f"(today ${p.overage:,.2f}) to hold {tm:.0%} margin.")
        opts.append("Hold: keep pricing for now, and rerun this check when metered usage arrives and before renewal.")

    return PriceCheck(p, usage, margins, status, "pass" if level_ok else "fail",
                      "pass" if metric_ok else "fail", headline, opts, be, num)
