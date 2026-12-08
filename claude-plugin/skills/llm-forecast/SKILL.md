---
name: llm-forecast
description: Forecasts LLM token use and spend by model and provider, compares forecasting methods on the user's own history, and checks whether pricing keeps its margin. Use when a user shares an OpenAI, Anthropic, OpenRouter, LiteLLM, FOCUS or similar usage export, or asks to forecast LLM spend, plan token budgets, find fading or ramping models, or test seat, credit, usage or commit pricing.
---

# llm-forecast

Run the `llm-forecast` command line tool instead of estimating forecasts or margins by hand. Run it, read the JSON outputs and explain them.

## Before running

- Work only on the files the user names or attaches. Do not search for other data.
- Tell the user that what the tool prints, and any file read to explain results, becomes part of the conversation. Suggest removing names, emails and API keys from the export first.
- Install only this pinned release from PyPI, in a virtual environment where possible: `pip install llm-forecast==0.1.0`. Ask before installing on the user's own computer.
- If installing or running code is not possible here, say so and give the user the commands to run themselves.

## Steps

1. Check how the file is read: `llm-forecast check FILE`. Confirm date range, models, accounts and totals with the user. If a column was missed, add `--map date=COL,model=COL,tokens=COL,account=COL`.
2. Forecast: `llm-forecast run FILE --next 8w --out results/llm_forecast`. Use the horizon the user asks for, such as `30d`, `8w` or `3m`. Add `--launch-prob 1` if a model launch is announced, or `--launch-prob 0` if none is expected.
3. Price check, only if the user sells a product built on language models. Ask for plan type, price, number of paying units and target margin, then run:
   `llm-forecast price-check --from results/llm_forecast --plan seat --price PRICE --units UNITS --target-margin 0.3 --yes`
   Plans are `seat`, `credits`, `usage` and `commit`. Add `--included` and `--overage` for credits or commit plans, and `--overage` for usage plans.
4. Read `results/llm_forecast/summary.json` and, if present, `results/price_check/price_check.json`. Report:
   - expected tokens and spend with the low to high range
   - which method did best per model, per provider and on the total, and whether the difference is significant
   - model stages and account segments, especially fading models and declining accounts
   - the price check status, headline and options
   - every entry in `notes`

For a trial without user data, run `llm-forecast demo`. It uses bundled synthetic data.

## Rules

- Quote numbers from the output files. Do not recompute them.
- Always give the range, not only the expected value.
- If another method beats this one, say so plainly.
- The price check tests the price metric against the cost driver. It does not measure customer value.
- Do not send the user's files or results to any other service.
