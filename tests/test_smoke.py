import json
import math
import os
from importlib import resources
from pathlib import Path

import pandas as pd

from llm_forecast import account_segments, forecast_tokens, load_tokens
from llm_forecast.cli import main
from llm_forecast.forecast import diebold_mariano, parse_horizon
from llm_forecast.readers import describe
from llm_forecast.price import Plan, break_even, run_price_check

SAMPLE = str(resources.files("llm_forecast") / "data" / "sample_usage_log.csv.gz")


def test_horizon_parsing():
    assert parse_horizon("28d") == 28
    assert parse_horizon("8w") == 56
    assert parse_horizon("3m") == 91
    assert parse_horizon(14) == 14


def test_sample_reads_as_litellm_with_accounts():
    df = load_tokens(SAMPLE)
    assert "litellm" in df.attrs["sources"]
    assert df["account"].nunique() == 40


def test_forecast_bounds_comparison_and_stages():
    df = load_tokens(SAMPLE)
    for h in ("7d", "28d", "8w"):
        r = forecast_tokens(df, h, compare=(h == "28d"))
        m = r.models
        assert (m["low"] <= m["forecast"] + 1e-6).all() and (m["forecast"] <= m["high"] + 1e-6).all()
        t = r.total
        assert t["tokens_low"] <= t["tokens_forecast"] <= t["tokens_high"]
    r = forecast_tokens(df, "28d")
    keys = set(r.comparison["key"])
    assert {"framework", "recent_level", "avg28", "holt_winters", "linear_trend"} <= keys
    assert abs(r.providers["replacement"]).max() < 1e-3 * r.providers["forecast"].max()
    assert set(r.stages["stage"]) == {"New", "Young", "Ramping", "Fading", "Sibling launched", "Mature"}
    assert r.stages["models_now"].sum() == r.params["models"]


def test_account_segments():
    a = account_segments(load_tokens(SAMPLE), 28)
    assert list(a["table"]["segment"]) == ["Steady, heavy", "Steady, mid-size", "Intermittent", "Declining", "Ramping"]
    assert abs(a["table"]["share_of_volume"].sum() - 1) < 1e-6


def test_dm_equal_losses_is_none():
    assert diebold_mariano([1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 9], 4) is None


def test_price_check_statuses():
    seat = Plan(kind="seat", price=30, cost=3.0, target_margin=0.3)
    assert break_even(seat) == 10
    assert run_price_check(seat, 2, 4, 9).status == "LEAK"
    assert run_price_check(seat, 1, 2, 4).status == "WATCH"
    assert run_price_check(seat, 6, 12, 24).status == "UNDERPRICED"
    credits = Plan(kind="credits", price=30, included=5, overage=5, cost=3.0, target_margin=0.3)
    assert run_price_check(credits, 3, 6, 12).status == "ALIGNED"
    usage = Plan(kind="usage", overage=3.5, cost=3.0, target_margin=0.3)
    assert run_price_check(usage, 1, 2, 4).status == "AT RISK"


def test_langfuse_observations(tmp_path):
    sample = Path(__file__).with_name("langfuse_observations.csv")
    df = load_tokens(sample)
    assert df.attrs["sources"] == ["langfuse"]
    assert df["date"].min() == pd.Timestamp("2026-06-01")
    assert df["date"].max() == pd.Timestamp("2026-06-02")
    assert df.groupby(["provider", "model", "account"])["tokens"].sum().to_dict() == {
        ("openai", "gpt-4.1", "team-a"): 1440,
        ("anthropic", "claude-sonnet-4", "team-b"): 1800,
    }
    assert math.isclose(df["cost"].sum(), 0.024)

    # With only input and output usage, add the two counts for each generation.
    observations = pd.read_csv(sample).drop(columns=["totalUsage", "totalCost"])
    path = tmp_path / "generations.json"
    observations.to_json(path, orient="records")
    result = load_tokens(path)
    assert result.attrs["sources"] == ["langfuse"]
    assert result["tokens"].sum() == 2880
    assert result["cost"].isna().all()


def test_azure_openai_metrics():
    sample = Path(__file__).with_name("azure_openai_metrics.json")
    df = load_tokens(sample)
    assert df.attrs["sources"] == ["azure"]
    # ProcessedPromptTokens + GeneratedTokens per deployment; TokenTransaction
    # (the same total) and AzureOpenAIRequests must not double count.
    assert df.groupby(["provider", "model"])["tokens"].sum().to_dict() == {
        ("azure-openai", "gpt-4o-prod"): 36000,
        ("azure-openai", "gpt-4o-mini"): 4000,
    }
    assert df["date"].min() == pd.Timestamp("2026-06-01")
    assert df["date"].max() == pd.Timestamp("2026-06-02")


def test_bedrock_invocation_logs():
    sample = Path(__file__).with_name("bedrock_invocation_logs.jsonl")
    df = load_tokens(sample)
    assert df.attrs["sources"] == ["bedrock"]
    assert df["date"].min() == pd.Timestamp("2026-06-01")
    assert df["date"].max() == pd.Timestamp("2026-06-02")
    assert df["account"].nunique() == 2
    # Plain model IDs, region-prefixed inference profile IDs (us., eu., global.,
    # apac.) and full ARNs all normalise to the same foundation model, so they
    # group together. Cache reads and writes add to inputTokenCount, and the two
    # records with no token counts at all are excluded rather than counted as zero.
    assert df.groupby(["provider", "model"])["tokens"].sum().to_dict() == {
        ("anthropic", "anthropic.claude-3-5-sonnet-20241022-v2:0"): 5950,
        ("anthropic", "anthropic.claude-3-haiku-20240307-v1:0"): 3560,
        ("meta", "meta.llama3-1-70b-instruct-v1:0"): 2850,
        ("amazon", "amazon.titan-text-express-v1"): 1000,
        ("amazon", "amazon.nova-pro-v1:0"): 1050,
        ("mistral", "mistral.mistral-large-2402-v1:0"): 1000,
        ("cohere", "cohere.command-r-plus-v1:0"): 400,
    }
    assert df["tokens"].sum() == 15810
    assert df["cost"].isna().all()


def test_openai_json_and_dayfirst_mapping(tmp_path):
    buckets = [{"object": "bucket", "start_time": 1767225600 + 86400 * d, "results": [
        {"object": "organization.usage.completions.result", "input_tokens": 1000 + d, "output_tokens": 200,
         "num_model_requests": 3, "model": "gpt-4.1"}]} for d in range(60)]
    p = tmp_path / "openai.json"
    p.write_text(json.dumps({"data": buckets}))
    df = load_tokens(str(p))
    assert df["provider"].unique().tolist() == ["openai"]
    assert df["tokens"].iloc[0] == 1200
    c = tmp_path / "custom.csv"
    pd.DataFrame({"usage_day": ["13/01/2026", "14/01/2026"], "engine": ["m1", "m1"], "units": [5, 7]}).to_csv(c, index=False)
    df = load_tokens(str(c), mapping={"date": "usage_day", "model": "engine", "tokens": "units"})
    assert df["date"].min() == pd.Timestamp("2026-01-13")


def test_demo_cli(tmp_path):
    main(["demo", "--out", str(tmp_path)])
    for f in ("llm_forecast/summary.json", "llm_forecast/method_comparison.csv", "llm_forecast/account_segments.csv",
              "llm_forecast/card.png", "price_check/price_check.json"):
        assert os.path.exists(tmp_path / f)
    pc = json.load(open(tmp_path / "price_check/price_check.json"))
    assert pc["status"] in {"LEAK", "WATCH", "AT RISK", "ALIGNED", "UNDERPRICED"}
    assert math.isfinite(pc["margin_pct"]["expected"])


def test_cite(capsys):
    main(["cite"])
    out = capsys.readouterr().out
    assert "Replacement and Expansion" in out and "@software" in out


def test_reference_numbers_on_sample():
    """Guard the method itself: if a change moves these numbers, the forecast logic changed.

    Update the reference values only when the change to the method is intended.
    """
    r = forecast_tokens(load_tokens(SAMPLE), "28d")
    assert math.isclose(r.total["tokens_forecast"], 166_763_611_688.6, rel_tol=0.005)
    assert math.isclose(r.total["spend_forecast"], 255_924.59, rel_tol=0.005)
    assert abs(r.accuracy["wape_framework_model"] - 0.1102) < 0.002
    assert abs(r.accuracy["wape_avg28_model"] - 0.1494) < 0.002
    assert r.accuracy["backtest_origins"] == 50
    assert r.accuracy["framework_rank"] == 2


def test_langfuse_keeps_embeddings_and_ignores_case(tmp_path):
    rows = [
        "traceId,type,startTime,model,inputUsage,outputUsage,totalUsage,totalCost,userId",
        "t1,GENERATION,2026-06-01T00:00:00Z,gpt-4.1,100,20,120,0.001,team-a",
        "t2,generation,2026-06-01T01:00:00Z,gpt-4.1,100,20,120,0.001,team-a",
        "t3,EMBEDDING,2026-06-01T02:00:00Z,text-embedding-3-small,500,0,500,0.0001,team-a",
        "t1,SPAN,2026-06-01T00:00:00Z,,100,20,120,0.001,team-a",
        "t2,EVENT,2026-06-01T01:00:00Z,,0,0,0,0,team-a",
    ]
    path = tmp_path / "mixed.csv"
    path.write_text("\n".join(rows) + "\n")
    df = load_tokens(path)
    assert df.attrs["sources"] == ["langfuse"]
    assert df.groupby("model")["tokens"].sum().to_dict() == {"gpt-4.1": 240, "text-embedding-3-small": 500}


def _litellm_spendlogs(tmp_path, rows):
    p = tmp_path / "spendlogs.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_litellm_blank_model_falls_back_to_model_group(tmp_path):
    days = pd.date_range("2026-01-01", periods=4).astype(str)
    rows = [dict(request_id=f"{d}{i}", startTime=d, model=m, model_group="team-gpt", api_key=k, user="",
                 team_id=None, total_tokens=100, prompt_tokens=60, completion_tokens=40, spend=0.01)
            for d in days for i, (m, k) in enumerate([("", "sk-a"), ("gpt-4o", "sk-b")])]
    df = load_tokens(_litellm_spendlogs(tmp_path, rows))
    assert "unknown" not in set(df["model"])
    assert "team-gpt" in set(df["model"])


def test_litellm_empty_team_id_falls_back_to_api_key(tmp_path):
    days = pd.date_range("2026-01-01", periods=4).astype(str)
    rows = [dict(request_id=f"{d}{k}", startTime=d, model="gpt-4o", model_group="gpt-4o", api_key=k, user="",
                 team_id=None, total_tokens=100, prompt_tokens=60, completion_tokens=40, spend=0.01)
            for d in days for k in ("sk-a", "sk-b")]
    df = load_tokens(_litellm_spendlogs(tmp_path, rows))
    assert df["account"].nunique() == 2


def test_zero_token_spend_is_reported_not_silent(tmp_path):
    days = pd.date_range("2026-01-01", periods=4).astype(str)
    rows = [dict(request_id=f"{d}", startTime=d, model="gpt-4o", model_group="gpt-4o", api_key="sk-a", user="",
                 team_id=None, total_tokens=100, prompt_tokens=60, completion_tokens=40, spend=0.01) for d in days]
    rows.append(dict(request_id="img", startTime=days[0], model="gpt-image-1", model_group="gpt-image-1",
                     api_key="sk-a", user="", team_id=None, total_tokens=0, prompt_tokens=0,
                     completion_tokens=0, spend=0.5))
    df = load_tokens(_litellm_spendlogs(tmp_path, rows))
    assert "gpt-image-1" not in set(df["model"])
    assert df.attrs["zero_token_rows"] == 1 and abs(df.attrs["zero_token_spend"] - 0.5) < 1e-9
    assert "spend but no tokens" in describe(df)


def test_litellm_daily_cache_columns(tmp_path):
    days = pd.date_range("2026-01-01", periods=4).astype(str)
    base = dict(model="claude-sonnet", model_group="claude-sonnet", custom_llm_provider="anthropic",
                api_key="k", user_id="u", completion_tokens=50, cache_creation_input_tokens=0, spend=0.02)
    # prompt smaller than cache reads: cache is separate, so it is added
    split = pd.DataFrame([dict(base, date=d, prompt_tokens=100, cache_read_input_tokens=900) for d in days])
    p1 = tmp_path / "daily_split.csv"; split.to_csv(p1, index=False)
    assert load_tokens(p1)["tokens"].iloc[0] == 1050
    # prompt already includes cache reads: no double count
    incl = pd.DataFrame([dict(base, date=d, prompt_tokens=1000, cache_read_input_tokens=900) for d in days])
    p2 = tmp_path / "daily_incl.csv"; incl.to_csv(p2, index=False)
    assert load_tokens(p2)["tokens"].iloc[0] == 1050
