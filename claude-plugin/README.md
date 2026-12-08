# llm-forecast plugin

This plugin lets Claude run llm-forecast, an open-source Python tool by Ankit Chopra, on a usage export you provide. It forecasts token use and spend with low and high ranges, compares the result with standard methods on your own history, shows which models are fading or ramping, and checks whether your pricing keeps its margin.

## What it runs and fetches

- Installs the package `llm-forecast`, pinned to version 0.1.0, from PyPI. Its dependencies are resolved by pip at install time.
- Runs the `llm-forecast` command on files you name, and writes reports to a `results` folder.
- Contains no hooks, servers, bundled code or credentials.

## Your data

The tool itself works where it is run and sends nothing out: no usage data and no telemetry. When Claude runs it, printed output and any file Claude reads to explain the results become part of your conversation with Claude. Remove names, emails and keys from exports before sharing them.

## Requirements

Python 3.10 or later, and an environment where Claude can run code and install packages.

## Examples

- "Forecast our token spend for the next 8 weeks from this LiteLLM export."
- "Does a $30 unlimited seat still hold a 30% margin?"
- "Run the llm-forecast demo and explain the results."

## Limits

Gains over the recent usage level are modest and depend on how fast models turn over. On stable usage a simpler method can do as well.

Source, method and issues: https://github.com/azc21086/llm-forecast

License: MIT
