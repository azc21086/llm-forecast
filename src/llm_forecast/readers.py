"""Read token usage in the formats people already have.

Everything is reduced to one small table: date, provider, model, tokens, cost (optional)
and account (optional: a team, project, workspace, API key or user).

Supported automatically: OpenAI usage API (JSON or flattened CSV), Anthropic usage
report (JSON or CSV), OpenRouter activity export or API, LiteLLM spend logs, Langfuse observations,
AWS Bedrock model invocation logs, Azure Monitor metrics exports for Azure OpenAI
(az monitor metrics list JSON), FOCUS billing exports (AWS, Azure, Google Cloud
and others), and any CSV, Excel, Parquet or JSON file whose columns can be matched
by name or by an explicit mapping.
"""

from __future__ import annotations

import glob
import json
import os
import re
import warnings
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
        return m, m.split(".", 1)[0].lower() or "unknown"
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


# Azure Monitor metric names for Azure OpenAI token usage (Microsoft.CognitiveServices/
# accounts): ProcessedPromptTokens = input, GeneratedTokens = output,
# TokenTransaction = input + output. Dimensions: ModelDeploymentName / ModelName.
_AZURE_TOKEN_METRICS = {
    "processedprompttokens": "input_tokens",
    "generatedtokens": "output_tokens",
    "tokentransaction": "tokens",
}


def _flatten_azure_metrics(obj):
    """Flatten `az monitor metrics list` JSON for an Azure OpenAI resource.

    Shape: {value: [{name: {value: <metric>}, timeseries: [{metadatavalues:
    [{name: {value: ModelDeploymentName}, value: <deployment>}], data:
    [{timeStamp, total}]}]}]}. Returns None when obj is not that shape.
    TokenTransaction (the total) is dropped when the prompt/generated split is
    also present, so tokens are not double counted.
    """
    if not isinstance(obj, dict) or not isinstance(obj.get("value"), list):
        return None
    series = []
    for metric in obj["value"]:
        if not isinstance(metric, dict) or not isinstance(metric.get("timeseries"), list):
            return None
        name = metric.get("name")
        name = name.get("value") if isinstance(name, dict) else name
        field = _AZURE_TOKEN_METRICS.get(_key(name or "").replace("_", ""))
        if field is None:
            continue
        for ts in metric["timeseries"]:
            dims = {}
            for mv in ts.get("metadatavalues") or []:
                dim = mv.get("name")
                dim = dim.get("value") if isinstance(dim, dict) else dim
                if dim:
                    dims[_key(dim).replace("_", "")] = mv.get("value")
            model = dims.get("modelname") or dims.get("modeldeploymentname") or "azure-openai"
            for point in ts.get("data") or []:
                if point.get("total") is None:
                    continue
                series.append((field, {"date": point.get("timeStamp"), "model": model,
                                       "provider": "azure-openai", "azure_metric": name,
                                       field: point["total"]}))
    if not series:
        return None
    fields = {f for f, _ in series}
    if "tokens" in fields and fields & {"input_tokens", "output_tokens"}:
        series = [(f, r) for f, r in series if f != "tokens"]
    return pd.DataFrame([r for _, r in series])


def _flatten_buckets(obj) -> pd.DataFrame:
    """OpenAI and Anthropic usage APIs return {data: [{start, results: [...]}, ...]}."""
    azure = _flatten_azure_metrics(obj)
    if azure is not None:
        return azure
    buckets = obj.get("data", obj) if isinstance(obj, dict) else obj
    if isinstance(buckets, list):
        buckets = [_drop_bodies(b) for b in buckets]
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


MAX_MODELS = 5000          # real exports hold tens to hundreds; a request id column holds thousands
MAX_DATE_SPAN_DAYS = 20 * 366
MAX_TOKENS_PER_ROW = 1e15   # a quadrillion tokens for one model in one period is not real usage


def check_date_span(first, last) -> None:
    """Refuse date ranges that cannot be real usage, such as a blank read as year 1."""
    span = (pd.Timestamp(last) - pd.Timestamp(first)).days
    if pd.Timestamp(first).year < 2000 or pd.Timestamp(last).year > 2100:
        raise ValueError(
            f"The dates run from {pd.Timestamp(first).date()} to {pd.Timestamp(last).date()}, outside the years "
            "2000 to 2100. A date column was probably misread (a placeholder, a blank or a different kind of "
            "number). Fix those rows, or point --map date=<column> at the right column.")
    if span > MAX_DATE_SPAN_DAYS:
        raise ValueError(
            f"The dates run from {pd.Timestamp(first).date()} to {pd.Timestamp(last).date()}, "
            f"which is over 20 years. A date column was probably misread (a placeholder such as "
            f"0001-01-01 or a blank). Remove or fix those rows, or point --map date=<column> at the right column.")


def _bedrock_account(arn) -> Optional[str]:
    """The role or user name from a caller ARN, without the AWS account number or session name.

    arn:aws:sts::123456789012:assumed-role/team-a/alice@example.com  ->  team-a
    arn:aws:iam::123456789012:user/alice                             ->  alice
    The session name is often a person's email, and the account number is not needed to separate callers.
    """
    text = str(arn).strip()
    if not text.lower().startswith("arn:"):
        return text
    resource = text.split(":", 5)[-1]
    parts = resource.split("/")
    if parts[0] == "assumed-role" and len(parts) >= 2:
        return parts[1]
    if len(parts) >= 2:
        return parts[-1]
    return resource or text


def _drop_bodies(rec):
    """Bedrock invocation logs can hold the full prompt and response. They are not needed for token
    counts, so they are dropped as each record is read and never held in the table."""
    if isinstance(rec, dict):
        for part, key in (("input", "inputBodyJson"), ("output", "outputBodyJson")):
            if isinstance(rec.get(part), dict):
                rec[part] = {k: v for k, v in rec[part].items() if k != key}
    return rec


def read_any(path: PathLike) -> pd.DataFrame:
    try:
        return _read_any(path)
    except RecursionError:
        raise ValueError(f"{path} is nested too deeply to read as usage data.") from None
    except MemoryError:
        raise ValueError(f"{path} is too large or too wide to read in the memory available. "
                         "Split it into smaller files or keep only the date, model and token columns.") from None


def _read_any(path: PathLike) -> pd.DataFrame:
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
        with open(p, encoding="utf-8-sig") as f:
            return pd.json_normalize([_drop_bodies(json.loads(line)) for line in f if line.strip()], sep="_")
    if ext == "json":
        with open(p, encoding="utf-8-sig") as f:
            obj = json.load(f)
        return _flatten_buckets(obj)
    raise ValueError(f"Unsupported file type: {p}")


# ----------------------------------------------------------------------------- matching

def detect_source(columns: Iterable[str]) -> str:
    cols = {_key(c) for c in columns}
    if "azure_metric" in cols:
        return "azure"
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


_HINT_WORDS = {
    "date": ("date", "day", "time", "period", "month", "week", "start", "created", "at"),
    "tokens": ("token", "count", "quantity", "usage", "units", "total", "volume"),
}


def _suggest(df: pd.DataFrame, field: str) -> str:
    """One line naming the most likely column for a field and the exact option to use."""
    words = _HINT_WORDS[field]
    best = None
    for c in df.columns:
        low = _key(c)
        if field == "tokens" and not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if field == "date" and not (pd.api.types.is_datetime64_any_dtype(df[c]) or
                                    not pd.api.types.is_numeric_dtype(df[c])):
            continue
        if any(w in low for w in words):
            best = c
            break
    if best is None:
        return ""
    return (f" Closest match: '{best}'. Try --map {field}={best} on the command line, "
            f"or mapping={{'{field}': '{best}'}} in Python.")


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
        return pd.to_datetime(s, unit=unit, utc=True, errors="coerce").dt.tz_localize(None)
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

def _is_frame(obj) -> bool:
    """True for a table object rather than a path: a pandas DataFrame, or anything that can
    hand over a pandas DataFrame (Polars, PyArrow, Spark, Dask, DuckDB, Vertica and similar)."""
    if isinstance(obj, (str, os.PathLike, bytes)):
        return False
    if isinstance(obj, pd.DataFrame):
        return True
    return any(callable(getattr(obj, name, None))
               for name in ("to_pandas", "toPandas", "compute", "df", "to_df", "__dataframe__"))


def _to_pandas(obj) -> pd.DataFrame:
    """Turn a table object into a pandas DataFrame. Lazy tables are pulled into memory, so
    group them to one row per day, model and account first (see the README)."""
    if isinstance(obj, pd.DataFrame):
        return obj.copy()
    for name in ("to_pandas", "toPandas", "compute", "df", "to_df"):
        fn = getattr(obj, name, None)
        if callable(fn):
            try:
                out = fn()
            except TypeError:
                continue
            if isinstance(out, pd.DataFrame):
                return out.copy()
    if hasattr(obj, "__dataframe__"):
        return pd.api.interchange.from_dataframe(obj.__dataframe__())
    raise TypeError(f"Could not turn {type(obj).__name__} into a pandas DataFrame. "
                    "Pass a pandas DataFrame, a file path, or call .to_pandas() yourself.")


def _raw_tables(data):
    """Yield (label, raw DataFrame) for a path, a list of paths, a table object, or a list mixing both."""
    items = list(data) if isinstance(data, (list, tuple)) else [data]
    if not any(_is_frame(i) for i in items):
        for path in _expand_paths(data):
            yield path, read_any(path)
        return
    for item in items:
        if _is_frame(item):
            yield "<table>", _to_pandas(item)
        else:
            for path in _expand_paths(item):
                yield path, read_any(path)


def load_tokens(paths, source: str = "auto", mapping: Optional[Dict[str, str]] = None,
                freq: str = "D") -> pd.DataFrame:
    """Load token usage into columns: date, provider, model, tokens, cost.

    paths   : file, list of files, folder or glob pattern, or a table object (a pandas
              DataFrame, or anything with .to_pandas(), such as Polars, PyArrow, Spark, Dask
              or DuckDB results), or a list mixing these
    source  : 'auto' or one of openai, anthropic, openrouter, litellm, langfuse, bedrock, azure, focus, generic
    mapping : optional {field: column}, fields date, model, provider, tokens,
              input_tokens, output_tokens, cost
    freq    : 'D' daily (default), 'W' weekly or 'MS' monthly aggregation
    """
    frames = []
    for _label, raw in _raw_tables(paths):
        raw.columns = [str(c) for c in raw.columns]
        src = detect_source(raw.columns) if source == "auto" else source
        frames.append(_normalize_tokens(raw, src, mapping))
    skipped = sum(f.attrs.get("unreadable_dates", 0) for f in frames)
    if skipped:
        seen = sum(f.attrs.get("rows_seen", 0) for f in frames)
        warnings.warn(f"{skipped:,} of {seen:,} rows had a date that could not be read and were skipped. "
                      "Run 'llm-forecast check <file>' to see how the date column was read.",
                      UserWarning, stacklevel=2)
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise ValueError("No usable rows were found. Either the file has no data rows or none of the dates "
                         "could be read. Run 'llm-forecast check <file>' to see how the columns were read.")
    for col in ("tokens", "cost"):
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)   # "inf" text and overflow are not usage
    df["date"] = df["date"].dt.to_period({"D": "D", "W": "W", "MS": "M"}.get(freq, "D")).dt.start_time
    if "account" not in df or df["account"].nunique(dropna=True) < 2:
        df["account"] = None
    keys = ["date", "provider", "model"] + (["account"] if df["account"].notna().any() else [])
    out = df.groupby(keys, as_index=False, dropna=False)[["tokens", "cost"]].sum(min_count=1)
    empty = out["tokens"].fillna(0) <= 0
    skipped_cost = float(out.loc[empty, "cost"].sum()) if out["cost"].notna().any() else 0.0
    skipped_rows = int((empty & (out["cost"].fillna(0) > 0)).sum())
    out = out[~empty].sort_values(keys).reset_index(drop=True)
    if out.empty:
        raise ValueError(
            f"No usable rows were found. {len(df)} rows had a readable date, but none had a token count above "
            "zero. Run 'llm-forecast check <file>' to see which column was used for tokens.")
    if not np.isfinite(out["tokens"]).all() or out["tokens"].max() > MAX_TOKENS_PER_ROW:
        raise ValueError("The token counts are too large to be real usage (over a quadrillion for one model "
                         "in one period). Check that the tokens column holds token counts and not ids or timestamps.")
    check_date_span(out["date"].min(), out["date"].max())
    n_models = out["model"].nunique()
    if n_models > MAX_MODELS:
        raise ValueError(f"The model column has {n_models:,} different values, which is more than {MAX_MODELS:,}. "
                         "It probably holds request ids or other unique values. Point --map model=<column> at "
                         "the column with model names.")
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
        out["account"] = (df[acct_col].map(lambda v: _bedrock_account(v) if pd.notna(v) else None)
                          if acct_col else None)
        unreadable = int(out["date"].isna().sum())
        out = out.dropna(subset=["date"])
        out.attrs["source"] = "bedrock"
        out.attrs["unreadable_dates"] = unreadable
        out.attrs["rows_seen"] = len(df)
        return out

    date_col = _find(df, "date", mapping)
    model_col = _find(df, "model", mapping)
    if date_col is None:
        raise KeyError("Could not find a date column. Use --map date=<column>. "
                       f"Columns found: {list(df.columns)}.{_suggest(df, 'date')}")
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
                       f"Columns found: {list(df.columns)}.{_suggest(df, 'tokens')}")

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
    unreadable = int(out["date"].isna().sum())
    out = out.dropna(subset=["date"])
    out.attrs["source"] = src
    out.attrs["unreadable_dates"] = unreadable
    out.attrs["rows_seen"] = len(df)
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
