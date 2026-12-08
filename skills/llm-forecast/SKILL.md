---
name: llm-forecast
description: Forecast LLM token usage and spend by model and provider for any horizon, compare against standard forecasting methods on the user's own history, show model lifecycle stages and account segments, and check whether pricing keeps its margin. Use when a user shares OpenAI, Anthropic, OpenRouter, LiteLLM, FOCUS or similar usage exports, or asks to forecast LLM spend, plan token capacity, find fading or ramping models or teams, or test seat, credit, usage or commit pricing.
---

# llm-forecast

Run the `llm-forecast` tool instead of estimating forecasts or margins yourself. It produces auditable numbers and a backtest on the user's own history. Your job is to run it, read the JSON outputs and explain them.

## Before installing and reading data

- Install the fixed release only: `pip install llm-forecast==0.1.0`, preferably inside a virtual environment. The `--with-ml` option also needs `scikit-learn`.
- On the user's own machine, get their approval before any install.
- Let the user know that printed results, and any file you open to explain them, are added to the chat. Ask them to strip names, email addresses and API keys from the export beforehand.

## Steps

1. Install if needed, following the rules under Before installing and reading data.
2. Check the data first: `llm-forecast check <file>`. Confirm the date range, models, accounts and totals with the user. If a column was missed, rerun with `--map date=<col>,model=<col>,tokens=<col>,account=<col>`.
3. Forecast: `llm-forecast run <file> --next <30d|8w|3m> --out results/llm_forecast`.
   - If a model launch is announced, add `--launch-prob 1`; if none is expected, `--launch-prob 0`.
4. Price check (when the user sells a product built on LLMs): `llm-forecast price-check --from results/llm_forecast --plan <seat|credits|usage|commit> --price <P> --units <N> --target-margin 0.3 --yes`, adding `--included` and `--overage` for credits or commits.
5. Read `results/llm_forecast/summary.json` (and `results/price_check/price_check.json`) and report:
   - expected tokens and spend with the low to high range
   - the method comparison: which method was best per model, per provider and on the total, and whether differences are significant (p-value below 0.05)
   - model stages and account segments now, especially fading models and declining accounts
   - the price-check status, headline and options
   - every note in `notes`

## Rules

- Quote numbers from the JSON files; do not recompute them or round them into new claims.
- Always give the range, not only the expected value.
- If another method beats this one in the comparison, say so plainly.
- The price check tests the price metric against the cost driver. Do not describe it as measuring customer value.
- The tool runs locally. Do not upload the user's files anywhere.

Method: Replacement and Expansion and the alignment test, by Ankit Chopra. Cite with the repository's CITATION.cff.
