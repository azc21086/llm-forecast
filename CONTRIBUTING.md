# Contributing

Thanks for helping. The most useful contributions, in order:

1. **Readers for more export formats.** Google Vertex AI, Azure OpenAI, AWS Bedrock invocation logs, Langfuse, Helicone, Portkey and others. A reader only needs to turn a file into the columns `date, provider, model, tokens, cost`. Add aliases to `ALIASES` in `src/llm_forecast/readers.py`, or a branch in `_normalize_tokens` if the format needs flattening, plus a small anonymised sample in `tests/`.
2. **Results on public data.** Run `llm-forecast run` on a public token dataset and share the method comparison table in an issue. Results where the forecast does *not* help are just as useful.
3. **Bug reports** with the output of `llm-forecast check your_file` (it shows column names and totals, not your rows).

## Ground rules

- Keep the method faithful: rules learn only from windows that closed before each forecast date.
- No real company data in the repository. Use synthetic or public data.
- Run `pytest` before opening a pull request.

## Development

```bash
git clone https://github.com/azc21086/llm-forecast
cd llm-forecast
pip install -e ".[dev]"
pytest
python examples/make_sample_data.py   # regenerate bundled sample data
```
