import pandas as pd
from h import S, md, py, norun

DOC = "https://pandas.pydata.org/docs/reference/api/"
TS = 't = df.assign(created_at=pd.to_datetime(df["created_at"]), correct=df["gold"] == df["pred"])'

# ============================================================== read_parquet
read_parquet = dict(
    slug="read_parquet", file="39_read_parquet", tier="less", title="pandas.read_parquet", obj=pd.read_parquet,
    url=DOC + "pandas.read_parquet.html",
    what="Reads a Parquet file (or a folder of Parquet files) into a DataFrame. Parquet is columnar, compressed and **keeps dtypes**.",
    ladder="S32 data engineering (cleaned Bangla corpus as Parquet, queried with DuckDB), Hugging Face datasets (stored as Parquet on the Hub), and large eval logs where CSV is too slow.",
    returns="A `DataFrame`.",
    intro="The examples first write the ticket data as Parquet (see file 40, `to_parquet`), including a partitioned folder.",
    params={
        "path": "file path, folder (partitioned dataset), URL, or file-like object",
        "engine": "`'pyarrow'` (use this); `'auto'`/`'fastparquet'` are **deprecated in 3.1**",
        "columns": "read only these columns (very cheap with Parquet)",
        "storage_options": "options for remote storage (S3, GCS, HTTP)",
        "dtype_backend": "`'numpy_nullable'` or `'pyarrow'` dtypes",
        "filesystem": "a pyarrow or fsspec filesystem object",
        "filters": "row filters pushed down to the reader, e.g. `[('lang', '==', 'banglish')]`",
        "to_pandas_kwargs": "options for pyarrow's `Table.to_pandas()`",
        "**kwargs": "passed on to the engine (`pyarrow.parquet.read_table`)",
    },
    sections=[
        S("path — file or folder", ["path"],
          py('''
df.to_parquet("tickets.parquet", index=False)
p = pd.read_parquet("tickets.parquet")
p.shape, p.equals(df)
'''),
          md("A folder of Parquet files (for example written with `partition_cols`) is read as one table, and the partition column comes back:"),
          py('''
df.to_parquet("tickets_by_lang", partition_cols=["lang"], index=False)
import os
print(sorted(os.listdir("tickets_by_lang")))
pd.read_parquet("tickets_by_lang")["lang"].value_counts()
'''),
          ),
        S("columns — read only what you need", ["columns"],
          md("Parquet stores each column separately, so reading 3 of 13 columns skips most of the file. On a 10 GB corpus this is the difference between seconds and minutes:"),
          py('pd.read_parquet("tickets.parquet", columns=["ticket_id", "gold", "pred"]).head(3)'),
          ),
        S("filters — skip rows at read time", ["filters"],
          md("Filters are pushed into the reader. With partitioned data, whole folders are skipped; with row-group statistics, whole chunks are. A list of tuples means AND; a list of lists means OR of ANDs:"),
          py('pd.read_parquet("tickets_by_lang", filters=[("lang", "==", "banglish")]).shape'),
          py('pd.read_parquet("tickets.parquet", filters=[("model", "==", "llm"), ("confidence", "<", 0.6)])[["ticket_id", "confidence"]]'),
          py('pd.read_parquet("tickets.parquet", filters=[[("channel", "==", "facebook")], [("latency_ms", ">", 850)]])[["ticket_id", "channel", "latency_ms"]]'),
          ),
        S("engine — pyarrow", ["engine"],
          py('pd.read_parquet("tickets.parquet", engine="pyarrow").shape'),
          py('pd.read_parquet("tickets.parquet", engine="auto").shape'),
          ),
        S("dtype_backend — nullable or Arrow dtypes", ["dtype_backend"],
          py('pd.read_parquet("tickets.parquet", dtype_backend="pyarrow").dtypes[["latency_ms", "tokens", "gold"]]'),
          py('pd.read_parquet("tickets.parquet", dtype_backend="numpy_nullable").dtypes[["latency_ms", "tokens", "gold"]]'),
          ),
        S("to_pandas_kwargs — control the Arrow → pandas conversion", ["to_pandas_kwargs"],
          md("These options go to `pyarrow.Table.to_pandas()`. For example, `strings_to_categorical=True` loads every text column as `category`, which saves a lot of memory on label-like columns. (`types_mapper` is not allowed here, because pandas sets it itself.)"),
          py('pd.read_parquet("tickets.parquet", to_pandas_kwargs={"strings_to_categorical": True}).dtypes[["model", "lang", "confidence"]]'),
          ),
        S("**kwargs — engine options", ["**kwargs"],
          md("Extra keywords go to `pyarrow.parquet.read_table`, e.g. `use_threads=False` for deterministic single-threaded reads in tests:"),
          py('pd.read_parquet("tickets.parquet", use_threads=False).shape'),
          ),
        S("filesystem / storage_options — remote data", ["filesystem", "storage_options"],
          md("`filesystem` takes a pyarrow or fsspec filesystem object. Locally:"),
          py('''
import pyarrow.fs as pafs
pd.read_parquet("tickets.parquet", filesystem=pafs.LocalFileSystem()).shape
'''),
          md("For S3/GCS/HF Hub you'd pass `storage_options` (credentials) or an `s3fs`/`gcsfs` filesystem. Not run here, because it needs network access:"),
          norun('''
pd.read_parquet("s3://corpus/bangla/clean/", storage_options={"anon": False}, columns=["text"])
pd.read_parquet("hf://datasets/<user>/<repo>/data/train-00000-of-00001.parquet")
'''),
          ),
    ],
    gotchas=[
        "Parquet keeps dtypes, so `created_at` stays datetime and categories stay categories. CSV round-trips lose that.",
        "For queries over many Parquet files, DuckDB (`duckdb.sql(\"select ... from 'data/*.parquet'\").df()`) is often faster than loading everything into pandas (S32).",
    ],
)

# ============================================================== to_parquet
to_parquet = dict(
    slug="to_parquet", file="40_to_parquet", tier="less", title="DataFrame.to_parquet", obj=pd.DataFrame.to_parquet,
    url=DOC + "pandas.DataFrame.to_parquet.html",
    what="Writes a DataFrame to Parquet: columnar, compressed, typed.",
    ladder="S32: storing the cleaned corpus and golden sets as Parquet for DuckDB/Spark and HF Hub releases; also any intermediate result you'll read back in Python.",
    returns="`None` when writing to a path; the file as `bytes` when `path=None`.",
    params={
        "path": "file path, folder (with `partition_cols`), or `None` to return bytes",
        "engine": "`'pyarrow'` (use this); `'auto'`/`'fastparquet'` are **deprecated in 3.1**",
        "compression": "`'snappy'` (default), `'gzip'`, `'brotli'`, `'lz4'`, `'zstd'`, or `None`",
        "index": "`True` write the index, `False` don't, `None` (default) only if it's not a plain RangeIndex",
        "partition_cols": "write a folder tree split by these columns",
        "storage_options": "options for remote storage",
        "filesystem": "a pyarrow or fsspec filesystem object",
        "**kwargs": "passed to the engine (e.g. `row_group_size`)",
    },
    sections=[
        S("path — file, folder or bytes", ["path"],
          py('''
import os
df.to_parquet("t.parquet")
df.to_csv("t.csv", index=False)
os.path.getsize("t.parquet"), os.path.getsize("t.csv")
'''),
          md("On 32 rows Parquet is *bigger* (it stores a schema and metadata). From a few thousand rows up it's usually several times smaller than CSV, and much faster to read."),
          py('b = df.to_parquet()\ntype(b), len(b)'),
          md("Types survive the round trip; with CSV they don't:"),
          py('''
typed = df.assign(created_at=pd.to_datetime(df["created_at"]), model=df["model"].astype("category"))
typed.to_parquet("typed.parquet"); typed.to_csv("typed.csv", index=False)
pd.DataFrame({"parquet": pd.read_parquet("typed.parquet").dtypes, "csv": pd.read_csv("typed.csv").dtypes}).loc[["created_at", "model", "latency_ms"]]
'''),
          ),
        S("compression — size vs speed", ["compression"],
          py('''
big = pd.concat([df] * 500, ignore_index=True)
for c in ["snappy", "gzip", "zstd", None]:
    big.to_parquet(f"big_{c}.parquet", compression=c)
    print(f"{str(c):7}", os.path.getsize(f"big_{c}.parquet"), "bytes")
big.to_csv("big.csv", index=False)
print("csv    ", os.path.getsize("big.csv"), "bytes")
'''),
          ),
        S("index — keep the index or not", ["index"],
          py('''
f = df.set_index("ticket_id")
f.to_parquet("idx_true.parquet")                  # index=None → a non-default index is kept
pd.read_parquet("idx_true.parquet").index[:3].tolist()
'''),
          py('''
f.to_parquet("idx_false.parquet", index=False)
pd.read_parquet("idx_false.parquet").index[:3].tolist(), "ticket_id" in pd.read_parquet("idx_false.parquet").columns
'''),
          md("With `index=False` the `ticket_id` index is **lost**. Reset it into a column first if you want to keep it."),
          ),
        S("partition_cols — one folder per value", ["partition_cols"],
          py('''
df.to_parquet("parts", partition_cols=["model", "lang"])
for root, dirs, files in sorted(os.walk("parts")):
    if files:
        print(root, len(files), "file(s)")
'''),
          md("Readers can skip whole folders with `filters` (file 39). Partition by columns you filter on often and that have few distinct values; never by IDs."),
          ),
        S("engine — pyarrow", ["engine"],
          py('df.to_parquet("e.parquet", engine="pyarrow")'),
          py('df.to_parquet("e.parquet", engine="fastparquet")'),
          ),
        S("**kwargs — engine options", ["**kwargs"],
          md("`row_group_size` controls how many rows go in each chunk. Smaller groups let filters skip more data, but add overhead:"),
          py('''
import pyarrow.parquet as pq
big.to_parquet("rg.parquet", row_group_size=4000)
pq.ParquetFile("rg.parquet").num_row_groups
'''),
          ),
        S("filesystem / storage_options — remote targets", ["filesystem", "storage_options"],
          py('''
import pyarrow.fs as pafs
df.to_parquet("fs.parquet", filesystem=pafs.LocalFileSystem())
os.path.exists("fs.parquet")
'''),
          norun('df.to_parquet("s3://corpus/bangla/clean/part-000.parquet", storage_options={"key": "...", "secret": "..."})'),
          ),
    ],
    gotchas=[
        "Parquet needs `pyarrow` (`pip install pyarrow`).",
        "Columns with mixed Python types (e.g. ints and strings in one `object` column) fail to write. Fix the dtype first.",
    ],
)

# ============================================================== json_normalize
json_normalize = dict(
    slug="json_normalize", file="41_json_normalize", tier="less", title="pandas.json_normalize", obj=pd.json_normalize,
    url=DOC + "pandas.json_normalize.html",
    what="Flattens nested JSON (dicts inside dicts, lists of records) into a flat table with dotted column names.",
    ladder="Turning LLM API responses and agent traces into tables: `usage.prompt_tokens`, `choices[0].message`, tool-call lists (S3, S13, S20 cost analysis).",
    returns="A `DataFrame`.",
    intro="The input here is built from the first three tickets, shaped like an LLM classification API's response log:",
    params={
        "data": "dict, list of dicts, or a Series of dicts",
        "record_path": "path to a nested list to turn into rows",
        "meta": "fields from the parent level to repeat on each record row",
        "meta_prefix": "prefix for meta columns",
        "record_prefix": "prefix for record columns",
        "errors": "`'raise'` or `'ignore'` when a `meta` key is missing",
        "sep": "separator for nested names (default `'.'`)",
        "max_level": "how many levels deep to flatten (`None` = all)",
    },
    sections=[
        S("data — flatten nested dicts", ["data"],
          py('''
logs = [
    {"ticket_id": r.ticket_id, "model": r.model,
     "response": {"label": r.pred, "confidence": r.confidence,
                  "usage": {"tokens": int(r.tokens), "cost_usd": r.cost_usd}},
     "tags": [{"name": t, "source": "rule"} for t in r.tags.split("|")]}
    for r in df.head(3).itertuples()
]
logs[0]
'''),
          py('pd.json_normalize(logs)'),
          md("Lists (`tags`) stay as lists in a cell; nested **dicts** are flattened into dotted columns. A Series of dicts, for example a column of raw responses, works too:"),
          py('pd.json_normalize(pd.Series([l["response"] for l in logs]))'),
          ),
        S("record_path / meta — one row per list element", ["record_path", "meta"],
          md("Make one row per tag, carrying over fields from the parent record:"),
          py('pd.json_normalize(logs, record_path="tags", meta=["ticket_id", ["response", "label"]])'),
          md("This is how you flatten agent traces: one row per tool call, keeping the run ID and step."),
          ),
        S("record_prefix / meta_prefix — avoid name clashes", ["record_prefix", "meta_prefix"],
          py('pd.json_normalize(logs, record_path="tags", meta=["ticket_id"], record_prefix="tag.", meta_prefix="run.")'),
          ),
        S("errors — missing meta fields", ["errors"],
          md("Real logs are inconsistent. Here one record lacks `model`:"),
          py('''
broken = [dict(logs[0]), {k: v for k, v in logs[1].items() if k != "model"}]
pd.json_normalize(broken, record_path="tags", meta=["ticket_id", "model"])
'''),
          py('pd.json_normalize(broken, record_path="tags", meta=["ticket_id", "model"], errors="ignore")'),
          ),
        S("sep — column name separator", ["sep"],
          md("Dots in column names are awkward in `query()` and in SQL. Use `_` instead:"),
          py('pd.json_normalize(logs, sep="_").columns.tolist()'),
          ),
        S("max_level — how deep to flatten", ["max_level"],
          py('pd.json_normalize(logs, max_level=0).columns.tolist()'),
          py('pd.json_normalize(logs, max_level=1).columns.tolist()'),
          ),
    ],
    gotchas=[
        "For a column of JSON *strings*, parse first: `pd.json_normalize(df['raw'].map(json.loads))`.",
        "Lists inside records stay as lists; use `record_path` or `explode` (file 30) to turn them into rows.",
    ],
)

# ============================================================== to_datetime
to_datetime = dict(
    slug="to_datetime", file="42_to_datetime", tier="less", title="pandas.to_datetime", obj=pd.to_datetime,
    url=DOC + "pandas.to_datetime.html",
    what="Converts strings, numbers (epoch) or date components into pandas datetimes.",
    ladder="Making `created_at` usable for time-based analysis: tickets per day, cost per week, latency over a load test (S2, S20, S21), and log timestamps from traces.",
    returns="A datetime `Series` / `DatetimeIndex` / `Timestamp`, matching the input.",
    params={
        "arg": "strings, numbers, list/Series, or a DataFrame/dict of year/month/day… columns",
        "errors": "`'raise'` (default) or `'coerce'` (invalid → `NaT`)",
        "dayfirst": "parse `01/11` as 1 November",
        "yearfirst": "parse `26/11/01` with the year first",
        "utc": "return timezone-aware UTC datetimes",
        "format": "explicit `strftime` format, `'ISO8601'`, or `'mixed'`",
        "exact": "`True` (default) the format must match the whole string; `False` it may match a part",
        "unit": "unit of numeric input: `'s'`, `'ms'`, `'us'`, `'ns'`, `'D'`",
        "origin": "reference date for numeric input (default `'unix'` = 1970-01-01)",
        "cache": "cache conversions of repeated values (speed)",
    },
    sections=[
        S("arg — strings, numbers, components", ["arg"],
          py('''
ts = pd.to_datetime(df["created_at"])
ts.dtype, ts.iloc[0]
'''),
          py('ts.dt.day_name().value_counts().head(3)'),
          md("A DataFrame (or dict) with `year`, `month`, `day` (and optionally `hour` …) columns builds dates from parts:"),
          py('pd.to_datetime(pd.DataFrame({"year": [2026, 2026], "month": [11, 12], "day": [1, 5]}))'),
          ),
        S("format — tell it the layout", ["format"],
          md("An explicit format is fast and never ambiguous. Use it for anything non-ISO:"),
          py('pd.to_datetime(pd.Series(["01/11/2026 09:12", "13/11/2026 18:05"]), format="%d/%m/%Y %H:%M")'),
          md("`'ISO8601'` accepts any ISO variant; `'mixed'` guesses each element separately. It's slow and risky, so use it only for messy logs:"),
          py('pd.to_datetime(pd.Series(["2026-11-01", "2026-11-01T09:12:00Z", "2026-11-01 09:12:00.123"]), format="ISO8601", utc=True)'),
          py('pd.to_datetime(pd.Series(["2026-11-01", "Nov 2, 2026", "03/11/2026"]), format="mixed", dayfirst=True)'),
          md("Without a format, pandas infers one from the **first** value and applies it to all. A different layout later raises:"),
          py('pd.to_datetime(pd.Series(["2026-11-01", "01/11/2026"]))'),
          ),
        S("errors — bad values", ["errors"],
          md("`'coerce'` turns unparseable values into `NaT` (missing). Then you can count and inspect them:"),
          py('''
raw = pd.Series(["2026-11-01 09:12", "not a date", "2026-13-01 00:00"])
pd.to_datetime(raw, errors="coerce")
'''),
          py('pd.to_datetime(raw)'),
          ),
        S("dayfirst / yearfirst — ambiguous dates", ["dayfirst", "yearfirst"],
          py('pd.to_datetime("01/11/2026"), pd.to_datetime("01/11/2026", dayfirst=True)'),
          py('pd.to_datetime("26/11/01", yearfirst=True)'),
          md("Bangladesh writes dates day-first (01/11/2026 = 1 November). `dayfirst` is a hint, not a guarantee; an explicit `format` is safer."),
          ),
        S("unit / origin — epoch numbers", ["unit", "origin"],
          md("APIs and logs often store Unix timestamps. Seconds and milliseconds are both common, and `unit` must match:"),
          py('pd.to_datetime([1793524320], unit="s"), pd.to_datetime([1793524320000], unit="ms")'),
          md("`origin` changes the reference date. Here it's \"days since the eval started\":"),
          py('pd.to_datetime([0, 1, 7], unit="D", origin="2026-11-01")'),
          ),
        S("utc — timezone-aware output", ["utc"],
          md("Mixing timezones (Dhaka +06:00 and UTC) without `utc=True` gives an `object` column or an error. Normalize to UTC, then convert for display:"),
          py('''
mixed = pd.Series(["2026-11-01 09:12+06:00", "2026-11-01 03:30+00:00"])
u = pd.to_datetime(mixed, utc=True)
print(u)
print(u.dt.tz_convert("Asia/Dhaka"))
'''),
          ),
        S("exact — partial matches", ["exact"],
          md("With `exact=False`, the format can match **part** of the string, which is useful when timestamps are embedded in log lines:"),
          py('pd.to_datetime(pd.Series(["[2026-11-01] request ok"]), format="%Y-%m-%d", exact=False)'),
          py('pd.to_datetime(pd.Series(["[2026-11-01] request ok"]), format="%Y-%m-%d")'),
          ),
        S("cache — repeated values", ["cache"],
          md("With `cache=True` (default), each **unique** string is parsed once. Logs with many repeated timestamps get much faster; the results are identical:"),
          py('pd.to_datetime(pd.concat([df["created_at"]] * 100), cache=False).equals(pd.to_datetime(pd.concat([df["created_at"]] * 100)))'),
          ),
    ],
    gotchas=[
        "`NaT` is the datetime version of NaN; `isna()` detects it.",
        "In pandas 3, datetimes default to microsecond resolution (`datetime64[us]`).",
    ],
)

# ============================================================== resample
resample = dict(
    slug="resample", file="43_resample", tier="less", title="DataFrame.resample", obj=pd.DataFrame.resample,
    url=DOC + "pandas.DataFrame.resample.html",
    what="Groups rows into regular **time** buckets (per hour, day, week …): `groupby` for time.",
    ladder="Cost and token usage per day/week (S20 LLMOps dashboards), requests per minute during a load test (S21), and accuracy over time to spot drift (S17 \"success dropped and no code changed\").",
    returns="A `Resampler`. Call an aggregation (`.sum()`, `.mean()`, `.agg()`, `.size()`) on it.",
    params={
        "rule": "bucket size: `'h'`, `'6h'`, `'D'`, `'W'`, `'MS'`, …",
        "closed": "which bucket edge is inclusive: `'left'` or `'right'`",
        "label": "label each bucket by its `'left'` or `'right'` edge",
        "convention": "`PeriodIndex` only: `'start'` or `'end'` of the period",
        "on": "datetime column to use instead of the index",
        "level": "datetime level of a MultiIndex to use",
        "origin": "where buckets start: `'start_day'` (default), `'start'`, `'epoch'`, a Timestamp …",
        "offset": "shift the bucket edges by a timedelta (e.g. `'2h'`)",
        "group_keys": "include group keys in `.apply()` results",
    },
    sections=[
        S("rule / on — bucket size and which column", ["rule", "on"],
          py(TS),
          py('t.resample("D", on="created_at").agg(tickets=("ticket_id", "size"), cost_usd=("cost_usd", "sum"), accuracy=("correct", "mean")).round(4).head(5)'),
          md("Weekly buckets (each labelled with its end date, a Sunday):"),
          py('t.resample("W", on="created_at")["tokens"].sum()'),
          md("Empty buckets appear (they're not dropped); sizes are 0 and means are NaN:"),
          py('t.resample("6h", on="created_at")["ticket_id"].size().head(6)'),
          ),
        S("closed / label — bucket edges", ["closed", "label"],
          md("For 12-hour buckets: is 12:00 the end of the morning bucket or the start of the afternoon one? And is a bucket named by its start or its end?"),
          py('''
x = t.set_index("created_at")["ticket_id"]
print(x.resample("12h").size().head(3))
print(x.resample("12h", closed="right", label="right").size().head(3))
'''),
          ),
        S("origin / offset — where buckets start", ["origin", "offset"],
          md("Default buckets start at midnight (`'start_day'`). `offset` shifts them, e.g. to a business day that starts at 09:00; `origin='start'` starts at the first timestamp:"),
          py('x.resample("D", offset="9h").size().head(3)'),
          py('x.resample("D", origin="start").size().head(3)'),
          ),
        S("level — MultiIndex", ["level"],
          py('''
m = t.set_index(["model", "created_at"])
m.groupby(level="model").resample("5D", level="created_at")["cost_usd"].sum().round(5)
'''),
          ),
        S("group_keys — apply results", ["group_keys"],
          md("This matters when the applied function returns a same-shaped (transform-like) result. With `True`, the bucket label becomes an extra outer index level:"),
          py('''
cost = t.set_index("created_at")["cost_usd"]
print(cost.resample("5D", group_keys=True).apply(lambda s: s * 1000).head(3))
print(cost.resample("5D", group_keys=False).apply(lambda s: s * 1000).head(3))
'''),
          ),
        S("convention — PeriodIndex only", ["convention"],
          md("For period-indexed data (e.g. monthly periods), `convention` says whether, when **upsampling**, each value goes to the start or the end of its period. October's 100 lands in October's first week or its last:"),
          py('''
monthly = pd.Series([100, 120], index=pd.period_range("2026-10", periods=2, freq="M"))
print(monthly.resample("W", convention="start").asfreq().head(2))
print(monthly.resample("W", convention="end").asfreq().head(2))
'''),
          ),
        S("Per-group time series", [],
          md("`groupby` + `resample`: daily cost per model, as a wide table for a dashboard:"),
          py('t.groupby("model").resample("D", on="created_at")["cost_usd"].sum().unstack(0).round(5).head(4)'),
          ),
    ],
    gotchas=[
        "The index (or `on` column) must be datetime, so run `pd.to_datetime` first.",
        "`'M'` (month end) was renamed `'ME'`; use `'MS'` for month start. Hours are lower-case `'h'`.",
    ],
)

# ============================================================== rolling
rolling = dict(
    slug="rolling", file="44_rolling", tier="less", title="DataFrame.rolling", obj=pd.DataFrame.rolling,
    url=DOC + "pandas.DataFrame.rolling.html",
    what="Moving-window calculations: rolling mean, sum, quantile over the last *n* rows or the last *n* time units.",
    ladder="Smoothed accuracy/latency over time to see drift and regressions (S17, S20 online eval), and moving p95 latency during load tests (S21).",
    returns="A `Rolling` (or `Window`) object. Call an aggregation (`.mean()`, `.sum()`, `.quantile()`, `.agg()`) on it.",
    params={
        "window": "window size: an int (rows) or an offset like `'2D'` (time-based)",
        "min_periods": "minimum observations needed for a result (otherwise NaN)",
        "center": "label the window at its centre instead of its right edge",
        "win_type": "weighted window (`'triang'`, `'gaussian'`, …; needs SciPy)",
        "on": "datetime column for time-based windows (instead of the index)",
        "closed": "which window ends are inclusive: `'right'`, `'left'`, `'both'`, `'neither'`",
        "step": "evaluate every `step` rows only",
        "method": "`'single'` (column by column) or `'table'` (whole frame, numba only)",
    },
    sections=[
        S("window — last n rows", ["window"],
          py(TS),
          py('''
lab = t.dropna(subset=["gold"]).sort_values("created_at")
lab.assign(acc_roll5=lab["correct"].rolling(5).mean())[["ticket_id", "correct", "acc_roll5"]].head(7)
'''),
          md("The first 4 rows are NaN: a window of 5 needs 5 values."),
          ),
        S("min_periods — allow partial windows", ["min_periods"],
          py('lab["correct"].rolling(5, min_periods=1).mean().head(5).round(2).tolist()'),
          ),
        S("window as time + on — last n days", ["window", "on"],
          md("A time window covers \"the last 2 days\" however many rows that is. That's the right choice for irregular event data such as tickets or requests:"),
          py('lab.rolling("2D", on="created_at")["correct"].mean().round(2).head(6).tolist()'),
          ),
        S("closed — include the window edges?", ["closed"],
          md("For time windows the default is `'right'`: the window is (t − 1D, t], so it includes the current row. `'left'` is [t − 1D, t) and excludes the current row, which you want for \"history before this request\". `'both'` and `'neither'` include or exclude both ends; they differ from `'right'`/`'left'` only when an event falls exactly 1 day earlier:"),
          py('''
c = lab.set_index("created_at")["correct"]
pd.DataFrame({c_: c.rolling("1D", closed=c_).count() for c_ in ["right", "left", "both", "neither"]}).head(5)
'''),
          ),
        S("center — centred windows", ["center"],
          md("A centred window uses values on both sides. It's good for plots, never for monitoring, because it looks into the future:"),
          py('lab["confidence"].rolling(3, center=True).mean().round(3).head(4).tolist()'),
          ),
        S("step — evaluate fewer windows", ["step"],
          py('lab["confidence"].rolling(3, step=5).mean().round(3)'),
          ),
        S("win_type — weighted windows", ["win_type"],
          md("Weights from SciPy window functions. `'triang'` weights the middle values more; `'gaussian'` needs `std=` in the aggregation:"),
          py('lab["confidence"].rolling(5, win_type="triang").mean().round(3).tolist()[4:8]'),
          py('lab["confidence"].rolling(5, win_type="gaussian").mean(std=1.5).round(3).tolist()[4:8]'),
          ),
        S("method — table (numba)", ["method"],
          md("`'table'` passes all columns of the window at once to a numba-compiled function. It needs `engine='numba'` in the aggregation:"),
          py('lab[["confidence", "tokens"]].rolling(3, method="table").mean(engine="numba").round(2).tail(3)'),
          md("Without `engine='numba'`, `method='table'` fails with an unhelpful error:"),
          py('lab[["confidence", "tokens"]].rolling(3, method="table").mean().round(2).tail(1)'),
          ),
        S("Rolling p95 latency", [],
          py('''
r = t.dropna(subset=["latency_ms"]).query("model == 'llm'").sort_values("created_at")
r.assign(p95=r["latency_ms"].rolling(5).quantile(0.95))[["ticket_id", "latency_ms", "p95"]].tail(4)
'''),
          ),
    ],
    gotchas=[
        "Sort by time before rolling; the window follows row order.",
        "Related: `expanding()` (all rows so far, a cumulative mean) and `ewm()` (exponentially weighted).",
    ],
)

SPECS = [read_parquet, to_parquet, json_normalize, to_datetime, resample, rolling]
