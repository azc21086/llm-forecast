"""Generate the synthetic sample shipped with llm-forecast.

It imitates one company's LLM usage log (like a LiteLLM spend log): about 40 teams and apps
using models from four providers over 15 months. Nothing here is real data. It follows the
patterns reported in the Replacement and Expansion paper: weekday seasonality, new models
taking share from same-provider siblings over a few weeks while adding demand of their own,
and accounts that are steady, intermittent, declining or ramping.
Run: python examples/make_sample_data.py
"""

import os

import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
OUT = os.path.join(os.path.dirname(__file__), "..", "src", "llm_forecast", "data")
os.makedirs(OUT, exist_ok=True)

days = pd.date_range("2025-09-01", periods=455, freq="D")
n = len(days)
t = np.arange(n)
weekday = np.where(days.dayofweek >= 5, 0.55, 1.0)  # internal teams work less at weekends

# provider, model, launch day (negative = before the data starts), price per million tokens
catalog = [
    ("acme-ai", "acme-ai/atlas-1", -300, 3.0),
    ("acme-ai", "acme-ai/atlas-2", 110, 2.5),
    ("acme-ai", "acme-ai/atlas-2-mini", 230, 0.4),
    ("acme-ai", "acme-ai/atlas-3", 432, 2.0),
    ("borealis", "borealis/north-large", -300, 8.0),
    ("borealis", "borealis/north-fast", -120, 1.0),
    ("borealis", "borealis/north-large-2", 300, 6.0),
    ("cobalt", "cobalt/coder-7", -200, 0.9),
    ("cobalt", "cobalt/coder-8", 190, 0.8),
    ("echo", "echo/open-70b", -400, 0.3),
    ("echo", "echo/open-405b", 160, 0.9),
    ("echo", "echo/open-405b-2", 418, 0.8),
]
providers = ["acme-ai", "borealis", "cobalt", "echo"]


def adoption(age, speed=25.0):
    """Share pull of a model by age in days: ramps over about a month."""
    return np.where(age >= 0, 1 / (1 + np.exp(-(age - speed) / 7.0)), 0.0)


patterns = (["steady_heavy"] * 5 + ["steady_mid"] * 15 + ["intermittent"] * 6 +
            ["declining"] * 5 + ["ramping"] * 4 + ["new"] * 5)
rows = []
for k, pattern in enumerate(patterns):
    name = f"team-{k + 1:02d}"
    prov = rng.choice(providers, p=[0.45, 0.25, 0.2, 0.1])
    base = rng.lognormal(np.log(4e8 if pattern == "steady_heavy" else 4e7), 0.5)
    level = base * (1.0012 ** t)  # steady organic growth
    if pattern == "declining":
        start = rng.integers(150, 380)
        level = level * np.where(t > start, np.exp(-(t - start) / 45), 1.0)
    elif pattern == "ramping":
        start = rng.integers(200, 400)
        level = level * 0.3 * np.where(t > start, 1 + 4 * (1 - np.exp(-(t - start) / 30)), 1.0)
    elif pattern == "new":
        start = rng.integers(120, 420)
        level = np.where(t >= start, level * np.clip((t - start) / 21, 0, 1), 0.0)
    active = np.ones(n)
    if pattern == "intermittent":
        active = (rng.random(n) < 0.45) * rng.lognormal(0.3, 0.6, n)
    # launches in the provider expand the team's usage a little (expansion)
    models = [c for c in catalog if c[0] == prov]
    lift = np.ones(n)
    for _, _, launch, _ in models:
        if 0 < launch < n:
            lift *= 1 + rng.uniform(0.05, 0.2) * adoption(t - launch)
    total = level * lift * weekday * active * rng.lognormal(0, 0.12, n)
    # replacement: newer models pull share from older siblings
    pulls = np.array([adoption(t - launch) * (1.6 ** i) for i, (_, _, launch, _) in enumerate(models)])
    shares = pulls / np.maximum(pulls.sum(axis=0), 1e-12)
    for i, (_, model, _, price) in enumerate(models):
        vol = total * shares[i]
        for d in np.where(vol > 2e5)[0]:
            v = vol[d]
            rows.append({"startTime": f"{days[d].date()}T{rng.integers(0, 24):02d}:00:00Z", "team_id": name,
                         "model": model, "prompt_tokens": int(v * 0.75), "completion_tokens": int(v * 0.25),
                         "spend": round(v / 1e6 * price, 4)})

df = pd.DataFrame(rows)
df.insert(0, "request_id", [f"req-{i}" for i in range(len(df))])
df.to_csv(os.path.join(OUT, "sample_usage_log.csv"), index=False)
print(f"Wrote {len(df):,} rows to {os.path.abspath(os.path.join(OUT, 'sample_usage_log.csv'))}")
