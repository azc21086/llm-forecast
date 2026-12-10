"""Read token usage in the formats people already have.

Everything is reduced to one small table: date, provider, model, tokens, cost (optional)
and account (optional: a team, project, workspace, API key or user).

Supported automatically: OpenAI usage API (JSON or flattened CSV), Anthropic usage
report (JSON or CSV), OpenRouter activity export or API, LiteLLM spend logs, Langfuse observations,
AWS Bedrock model invocation logs, FOCUS billing exports (AWS, Azure, Google Cloud
and others), and any CSV, Excel, Parquet or JSON file whose columns can be matched
by name or by an explicit mapping.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Dict, Iterable, List, Optional, Union

import numpy as np
import pandas as pd

PathLike = Union[str, os.PathLike]

# Column names we recognise, lower case, compared after stripping spaces and dots.
ALIASES: Dict[str, List[str]] = {
    "date": ["date", "date_", "day", "usage_day", "usage_date", "timestamp", "time", "created_at",
             "createdat", "starttime", "start_time", "starting_at", "period", "month", "week",
             "chargeperiodstart", "billing_date", "usage_start_time", "bucket_start"],
    "model": ["model", "model_name", "modelname", "model_id", "model_slug", "model_permaslug",
              "model_group", "engine", "deployment", "llm", "skuid", "sku", "sku_id"],
    "provider": ["provider", "provider_name", "vendor", "publisher", "publishername",
                 "providername", "serviceprovidername", "custom_llm_provider", "api_provider"],
    "tokens": ["tokens", "total_tokens", "totaltokens", "totalusage", "token_count", "tokens_total", "units",
               "consumedquantity", "quantity"],
    "input_tokens": ["input_tokens", "prompt_tokens", "tokens_prompt", "native_tokens_prompt", "inputusage",
                     "uncached_input_tokens"],
    "output_tokens": ["output_tokens", "completion_tokens", "tokens_completion",
                      "native_tokens_completion", "outputusage"],
    "cost": ["cost", "spend", "total_cost", "totalcost", "usage", "amount", "billedcost", "effectivecost",
             "cost_usd", "usd", "price"],
    "account": ["account", "account_id", "team", "team_id", "team_alias", "project", "project_id",
                "workspace", "workspace_id", "api_key", "api_key_id", "key_alias", "user", "user_id", "userid",
                "end_user", "customer", "customer_id", "app", "app_name", "tenant", "tenant_id"],
}

# Extra input-token parts that some exports split out (added to input tokens).
EXTRA_INPUT_PARTS = ["cache_read_input_tokens", "cache_creation_ephemeral_1h_input_tokens",
                     "cache_creation_ephemeral_5m_input_tokens", "cache_creation_input_tokens"]

PROVIDER_KEYWORDS = [
    (r"^(gpt|o1|o3|o4|chatgpt|text-embedding|davinci|whisper|dall-e|codex)", "openai"),
    (r"claude", "anthropic"),
    (r"gemini|gemma|palm|bison", "google"),
    (r"llama|meta-", "meta-llama"),
    (r"mistral|mixtral|codestral|ministral|magistral|devstral", "mistralai"),
    (r"deepseek", "deepseek"),
    (r"qwen|qwq", "qwen"),
    (r"grok", "x-ai"),
    (r"command|cohere", "cohere"),
    (r"nova|titan", "amazon"),
    (r"phi-", "microsoft"),
    (r"kimi|moonshot", "moonshotai"),
    (r"glm|zhipu", "z-ai"),
]


def _key(name: str) -> str:
    return re.sub(r"[\s\.\-/]+", "_", str(name).strip().lower()).replace("__", "_")


def infer_provider(model: str) -> str:
    """Provider from a model name: 'openai/gpt-4.1' -> 'openai', 'claude-x' -> 'anthropic'."""
    m = str(model).strip()
    if "/" in m:
        return m.split("/", 1)[0].lower()
    low = m.lower()
    for pattern, provider in PROVIDER_KEYWORDS:
        if re.search(pattern, low):
            return provider
    return "other"


# Cross-Region inference profile IDs prefix the foundation model ID with a
# geography: us.anthropic.claude-..., eu.meta.llama..., global.anthropic....
_BEDROCK_PROFILE_PREFIXES = ("us", "eu", "apac", "ap", "au", "jp", "ca", "sa", "me", "af", "global")


def _bedrock_model(model_id) -> tuple:
    """(model, provider) from a Bedrock modelId.

    The same model can be named three ways in invocation logs: a plain foundation
    model ID (anthropic.claude-...), a cross-Region inference profile ID
    (us.anthropic.claude-...) or a full ARN (arn:aws:bedrock:...:inference-profile/
    us.anthropic.claude-... or ...:foundation-model/anthropic.claude-...). Normalise
    all three to the foundation model ID so they group together; the provider is
    the publisher prefix before the first dot, or "unknown" when there is none.
    """
    raw = str(model_id).strip()
    m = raw
    if m.lower().startswith("arn:"):
        m = m.rsplit("/", 1)[-1] if "/" in m else ""
    head, dot, _ = m.partition(".")
    if dot and head.lower() in _BEDROCK_PROFILE_PREFIXES:
        m = m[len(head) + 1:]
    if not m:
        return raw, "unknown"
    if "." in m:
        return m, m.split(".", 1)[0].lower()
    provider = infer_provider(m)
    return m, provider if provider != "other" else "unknown"


# ----------------------------------------------------------------------------- files

def _expand_paths(paths: Union[PathLike, Iterable[PathLike]]) -> List[str]:
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    out: List[str] = []
    for p in paths:
        p = str(p)
        if os.path.isdir(p):
            for ext in ("csv", "csv.gz", "tsv", "xlsx", "xls", "parquet", "json", "jsonl"):
                out.extend(sorted(glob.glob(os.path.join(p, f"*.{ext}"))))
        elif any(ch in p for ch in "*?["):
            out.extend(sorted(glob.glob(p)))
        else:
            out.append(p)
    if not out:
        raise FileNotFoundError(f"No data files found in {paths}")
    return out


def _flatten_buckets(obj) -> pd.DataFrame:
    """OpenAI and Anthropic usage APIs return {data: [{start, results: [...]}, ...]}."""
    buckets = obj.get("data", obj) if isinstance(obj, dict) else obj
    rows = []
    for b in buckets:
        if isinstance(b, dict) and isinstance(b.get("results"), list):
            start = b.get("start_time", b.get("starting_at"))
            for r in b["results"]:
                row = {"date": start}
                row.update(r)
                rows.append(row)
        elif isinstance(b, dict):
            rows.append(b)
    return pd.json_normalize(rows, sep="_")


def read_any(path: PathLike) -> pd.DataFrame:
    p = str(path)
    low = p.lower()
    if low.endswith((".csv.gz", ".csv.zip", ".tsv.gz")):
        return pd.read_csv(p, sep="\t" if ".tsv" in low else ",")
    ext = p.rsplit(".", 1)[-1].lower()
    if ext in ("csv", "txt"):
        return pd.read_csv(p)
    if ext == "tsv":
        return pd.read_csv(p, sep="\t")
    if ext in ("xlsx", "xls"):
        return pd.read_excel(p)
    if ext == "parquet":
        return pd.read_parquet(p)
    if ext == "jsonl":
        return pd.json_normalize([json.loads(line) for line in open(p) if line.strip()], sep="_")
    if ext == "json":
        with open(p) as f:
            obj = json.load(f)
        return _flatten_buckets(obj)
    raise ValueError(f"Unsupported file type: {p}")


# ----------------------------------------------------------------------------- matching

def detect_source(columns: Iterable[str]) -> str:
    cols = {_key(c) for c in columns}
    if {"consumedquantity", "chargeperiodstart"} <= cols or {"consumedquantity", "billedcost"} <= cols:
        return "focus"
    if "schematype" in cols or {"modelid", "input_inputtokencount"} <= cols:
        return "bedrock"
    if "uncached_input_tokens" in cols or "starting_at" in cols:
        return "anthropic"
    if "num_model_requests" in cols or "input_cached_tokens" in cols:
        return "openai"
    if {"traceid", "starttime"} <= cols and cols.intersection({"totalusage", "inputusage", "outputusage"}):
        return "langfuse"
    if "request_id" in cols and "spend" in cols:
        return "litellm"
    if "starttime" in cols and "spend" in cols:
        return "litellm"
    if {"tokens_prompt", "tokens_completion"} & cols or "model_permaslug" in cols or "endpoint_id" in cols:
        return "openrouter"
    return "generic"


def _find(df: pd.DataFrame, field: str, mapping: Optional[Dict[str, str]] = None) -> Optional[str]:
    if mapping and field in mapping:
        col = mapping[field]
        if col not in df.columns:
            raise KeyError(f"Mapped column '{col}' for '{field}' not found. Columns: {list(df.columns)}")
        return col
    keyed = {_key(c): c for c in df.columns}
    for alias in ALIASES.get(field, []):
        if alias in keyed:
            return keyed[alias]
    return None


def _blank(s: pd.Series) -> pd.Series:
    """True where a value is missing or an empty or whitespace-only string."""
    return s.isna() | s.astype(str).str.strip().isin(["", "nan", "None", "<NA>"])


def _matches(df: pd.DataFrame, field: str) -> List[str]:
    """All columns matching a field's aliases, in alias priority order."""
    keyed = {_key(c): c for c in df.columns}
    found: List[str] = []
    for alias in ALIASES.get(field, []):
        if alias in keyed and keyed[alias] not in found:
            found.append(keyed[alias])
    return found


def _model_series(df: pd.DataFrame, mapping: Optional[Dict[str, str]]) -> pd.Series:
    """Model name per row. Blank values fall back to the next model-like column, such as model_group."""
    cols = [_find(df, "model", mapping)] if mapping and "model" in mapping else _matches(df, "model")
    out = pd.Series(np.nan, index=df.index, dtype=object)
    for c in cols:
        gap = _blank(out)
        out = out.where(~gap, df[c].where(~_blank(df[c]), np.nan))
    return out.fillna("unknown").astype(str)


def _account_series(df: pd.DataFrame, mapping: Optional[Dict[str, str]]) -> Optional[pd.Series]:
    """Account per row, taken from the first matching column that actually separates rows.

    A column that is empty or constant (for example team_id when keys are not assigned to teams)
    is skipped in favour of the next one, such as api_key or user.
    """
    if mapping and "account" in mapping:
        cols = [_find(df, "account", mapping)]
    else:
        cols = _matches(df, "account")
    for c in cols:
        vals = df[c].where(~_blank(df[c]), np.nan)
        if vals.nunique(dropna=True) >= 2 or (mapping and "account" in mapping):
            return vals.astype(str).where(vals.notna(), None)
    return None


def _parse_dates(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        unit = "ms" if s.dropna().astype(float).median() > 1e11 else "s"
        return pd.to_datetime(s, unit=unit, utc=True).dt.tz_localize(None)
    txt = s.astype(str)
    parts = txt.str.extract(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})")
    dayfirst = False
    if parts[0].notna().any():
        a, b = parts[0].astype(float), parts[1].astype(float)
        if (a > 12).any() and not (b > 12).any():
            dayfirst = True
    d = pd.to_datetime(txt, utc=True, errors="coerce", format="mixed", dayfirst=dayfirst)
    return d.dt.tz_localize(None)


def _focus_token_multiplier(unit: str) -> float:
    u = str(unit).lower().replace(",", "")
    if "token" not in u:
        return np.nan
    m = re.search(r"(\d+(?:\.\d+)?)\s*([km]?)", u)
    if not m:
        return 1.0
    n = float(m.group(1))
    scale = {"k": 1e3, "m": 1e6}.get(m.group(2), 1.0)
    return n * scale


# ----------------------------------------------------------------------------- public

def load_tokens(paths, source: str = "auto", mapping: Optional[Dict[str, str]] = None,
                freq: str = "D") -> pd.DataFrame:
    """Load token usage into columns: date, provider, model, tokens, cost.

    paths   : file, list of files, folder or glob pattern
    source  : 'auto' or one of openai, anthropic, openrouter, litellm, langfuse, bedrock, focus, generic
    mapping : optional {field: column}, fields date, model, provider, tokens,
              input_tokens, output_tokens, cost
    freq    : 'D' daily (default), 'W' weekly or 'MS' monthly aggregation
    """
    frames = []
    for path in _expand_paths(paths):
        raw = read_any(path)
        raw.columns = [str(c) for c in raw.columns]
        src = detect_source(raw.columns) if source == "auto" else source
        frames.append(_normalize_tokens(raw, src, mapping))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = df["date"].dt.to_period({"D": "D", "W": "W", "MS": "M"}.get(freq, "D")).dt.start_time
    if "account" not in df or df["account"].nunique(dropna=True) < 2:
        df["account"] = None
    keys = ["date", "provider", "model"] + (["account"] if df["account"].notna().any() else [])
    out = df.groupby(keys, as_index=False, dropna=False)[["tokens", "cost"]].sum(min_count=1)
    empty = out["tokens"].fillna(0) <= 0
    skipped_cost = float(out.loc[empty, "cost"].sum()) if out["cost"].notna().any() else 0.0
    skipped_rows = int((empty & (out["cost"].fillna(0) > 0)).sum())
    out = out[~empty].sort_values(keys).reset_index(drop=True)
    out.attrs["sources"] = sorted({f.attrs.get("source", "generic") for f in frames})
    out.attrs["zero_token_spend"] = skipped_cost
    out.attrs["zero_token_rows"] = skipped_rows
    return out


def _normalize_tokens(raw: pd.DataFrame, src: str, mapping) -> pd.DataFrame:
    df = raw.copy()
    if src == "langfuse":
        # Langfuse records usage and cost on generation and embedding observations only;
        # spans, events and other types group work and would double count.
        type_col = next((c for c in df.columns if _key(c) == "type"), None)
        if type_col is not None:
            kinds = df[type_col].astype(str).str.strip().str.upper()
            df = df[kinds.isin(["GENERATION", "EMBEDDING"])]
    if src == "focus":
        unit_col = next((c for c in df.columns if _key(c) == "consumedunit"), None)
        if unit_col is not None:
            mult = df[unit_col].map(_focus_token_multiplier)
            df = df[mult.notna()].copy()
            mult = mult[mult.notna()]
        else:
            mult = pd.Series(1.0, index=df.index)
        qty = next(c for c in df.columns if _key(c) == "consumedquantity")
        df["__tokens"] = pd.to_numeric(df[qty], errors="coerce") * mult
        keyed = {_key(c): c for c in df.columns}
        model_col = (mapping or {}).get("model") or next(
            (keyed[k] for k in ("x_skudescription", "skumeter", "skuid", "chargedescription",
                                "resourcename", "servicename") if k in keyed), None)
        prov_col = _find(df, "provider", mapping)
        date_col = _find(df, "date", mapping)
        cost_col = next((c for c in df.columns if _key(c) == "billedcost"), None) or \
            next((c for c in df.columns if _key(c) == "effectivecost"), None)
        out = pd.DataFrame({
            "date": _parse_dates(df[date_col]),
            "model": df[model_col].astype(str) if model_col else "focus-ai",
            "tokens": df["__tokens"],
            "cost": pd.to_numeric(df[cost_col], errors="coerce") if cost_col else np.nan,
        })
        out["provider"] = df[prov_col].astype(str).str.lower() if prov_col else out["model"].map(infer_provider)
        out.attrs["source"] = "focus"
        return out
    if src == "bedrock":
        # AWS Bedrock model invocation logs (schema 1.0): one JSON record per request,
        # token counts nested under input/output and flattened by read_any.
        # https://docs.aws.amazon.com/bedrock/latest/userguide/model-invocation-logging.html
        keyed = {_key(c): c for c in df.columns}

        def _counts(name: str) -> pd.Series:
            col = keyed.get(name)
            if col is None:
                return pd.Series(np.nan, index=df.index, dtype=float)
            return pd.to_numeric(df[col], errors="coerce")

        # Cache reads and writes are reported as their own counts, separate from
        # inputTokenCount, so total input is the sum of all three (nothing dropped,
        # nothing double counted):
        # https://docs.aws.amazon.com/bedrock/latest/userguide/monitoring-runtime-metrics.html
        parts = pd.DataFrame({
            "input": _counts("input_inputtokencount"),
            "cache_read": _counts("input_cachereadinputtokencount"),
            "cache_write": _counts("input_cachewriteinputtokencount"),
            "output": _counts("output_outputtokencount"),
        })
        # min_count=1: a record with no token counts at all stays NaN (and is dropped
        # by the tokens > 0 filter in load_tokens) instead of becoming a real zero.
        tokens = parts.sum(axis=1, min_count=1)
        date_col = _find(df, "date", mapping)
        if date_col is None:
            raise KeyError("Could not find a date column. Use --map date=<column>. "
                           f"Columns found: {list(df.columns)}")
        model_col = (mapping or {}).get("model") or keyed.get("modelid")
        model_ids = df[model_col] if model_col else pd.Series("unknown", index=df.index)
        normalised = [_bedrock_model(v) for v in model_ids.fillna("unknown")]
        out = pd.DataFrame({
            "date": _parse_dates(df[date_col]),
            "model": [m for m, _ in normalised],
            "tokens": tokens,
            "cost": np.nan,
        })
        out["provider"] = [p for _, p in normalised]
        acct_col = keyed.get("identity_arn")
        out["account"] = (df[acct_col].astype(str).where(df[acct_col].notna(), None)
                          if acct_col else None)
        out = out.dropna(subset=["date"])
        out.attrs["source"] = "bedrock"
        return out

    date_col = _find(df, "date", mapping)
    model_col = _find(df, "model", mapping)
    if date_col is None:
        raise KeyError("Could not find a date column. Use --map date=<column>. "
                       f"Columns found: {list(df.columns)}")
    if model_col is None:
        df["__model"] = "all"
        model_col = "__model"

    tok_col = _find(df, "tokens", mapping)
    in_col = _find(df, "input_tokens", mapping)
    out_col = _find(df, "output_tokens", mapping)
    explicit_total = tok_col is not None and (mapping and "tokens" in mapping
                                              or _key(tok_col) not in ("units", "quantity"))
    if explicit_total or (tok_col is not None and not (in_col or out_col)):
        tokens = pd.to_numeric(df[tok_col], errors="coerce")
    elif in_col or out_col:
        tokens = pd.Series(0.0, index=df.index)
        for c in [in_col, out_col]:
            if c:
                tokens = tokens + pd.to_numeric(df[c], errors="coerce").fillna(0)
        if src == "anthropic":  # uncached input excludes cache reads and writes
            for part in EXTRA_INPUT_PARTS:
                match = next((c for c in df.columns if _key(c) == part), None)
                if match:
                    tokens = tokens + pd.to_numeric(df[match], errors="coerce").fillna(0)
        elif src == "litellm" or in_col is not None:
            # LiteLLM daily tables split cache reads and writes into their own columns. Providers
            # differ on whether prompt_tokens already includes them, so add them only on rows
            # where the prompt count is smaller than the cache count, which proves it excludes them.
            parts = [c for c in df.columns if _key(c) in EXTRA_INPUT_PARTS[:1] + EXTRA_INPUT_PARTS[3:]]
            if parts and in_col:
                cache = sum(pd.to_numeric(df[c], errors="coerce").fillna(0) for c in parts)
                prompt = pd.to_numeric(df[in_col], errors="coerce").fillna(0)
                tokens = tokens + cache.where((cache > 0) & (prompt < cache), 0)
    else:
        raise KeyError("Could not find token columns. Use --map tokens=<column>, or "
                       "input_tokens=<column>,output_tokens=<column>. "
                       f"Columns found: {list(df.columns)}")

    cost_col = _find(df, "cost", mapping)
    prov_col = _find(df, "provider", mapping)
    model = _model_series(df, mapping) if model_col != "__model" else df[model_col].astype(str)
    out = pd.DataFrame({
        "date": _parse_dates(df[date_col]),
        "model": model,
        "tokens": tokens,
        "cost": pd.to_numeric(df[cost_col], errors="coerce") if cost_col else np.nan,
    })
    out["provider"] = (df[prov_col].fillna("").astype(str).str.lower().replace("", np.nan)
                       if prov_col else pd.Series(np.nan, index=df.index, dtype=object))
    if not prov_col and src in ("openai", "anthropic"):
        out["provider"] = src
    out["provider"] = out["provider"].fillna(out["model"].map(infer_provider))
    out["account"] = _account_series(df, mapping)
    out = out.dropna(subset=["date"])
    out.attrs["source"] = src
    return out


def parse_mapping(text: Optional[str]) -> Optional[Dict[str, str]]:
    """'date=usage_day,model=engine' -> {'date': 'usage_day', 'model': 'engine'}"""
    if not text:
        return None
    if os.path.exists(text):
        with open(text) as f:
            return json.load(f)
    pairs = [p.split("=", 1) for p in text.split(",") if "=" in p]
    return {k.strip(): v.strip() for k, v in pairs}


def describe(df: pd.DataFrame) -> str:
    """Plain summary printed by check so users can confirm the data was read correctly."""
    lines = []
    if True:
        lines.append(f"Source format detected: {', '.join(df.attrs.get('sources', ['generic']))}")
        lines.append(f"Date range: {df['date'].min().date()} to {df['date'].max().date()} "
                     f"({df['date'].nunique()} periods)")
        lines.append(f"Providers: {df['provider'].nunique()}   Models: {df['model'].nunique()}")
        lines.append(f"Total tokens: {df['tokens'].sum():,.0f}")
        if df["cost"].notna().any():
            lines.append(f"Total cost: ${df['cost'].sum():,.2f}")
        if df.attrs.get("zero_token_rows"):
            lines.append(f"Left out of the token series: {df.attrs['zero_token_rows']} date and model groups with "
                         f"spend but no tokens (${df.attrs['zero_token_spend']:,.2f}), such as image, audio or fee rows")
        top = (df.groupby(["provider", "model"])["tokens"].sum().sort_values(ascending=False).head(10))
        lines.append("Top models by tokens:")
        for (p, m), v in top.items():
            lines.append(f"  {p:<14} {m:<40} {v:>18,.0f}")
        if "account" in df and df["account"].notna().any():
            lines.append(f"Accounts (teams, projects, keys or users): {df['account'].nunique()} "
                         "- account segments will be shown")
    return "\n".join(lines)
