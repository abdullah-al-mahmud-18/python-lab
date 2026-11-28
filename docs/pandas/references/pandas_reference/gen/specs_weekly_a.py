import pandas as pd
from h import S, md, py, norun

DOC = "https://pandas.pydata.org/docs/reference/api/"
C5 = '["ticket_id", "gold", "pred", "confidence", "model"]'

# ============================================================== describe
describe = dict(
    slug="describe", file="19_describe", tier="weekly", title="DataFrame.describe", obj=pd.DataFrame.describe,
    url=DOC + "pandas.DataFrame.describe.html",
    what="Summary statistics per column: count, mean, std, min, percentiles, max for numbers; count, unique, top, freq for text.",
    ladder="First look at latency/cost/confidence distributions (S2 p95, S20 cost, S25 tokens/sec), and sanity checks on new datasets (S32).",
    returns="A `DataFrame` of statistics (one column per described column).",
    params={
        "percentiles": "list of percentiles between 0 and 1 (default `[.25, .5, .75]`)",
        "include": "dtypes to describe: `'all'`, a list of dtypes, or `None` (numeric only)",
        "exclude": "dtypes to leave out",
    },
    sections=[
        S("Default — numeric columns only", [],
          py("df.describe().round(4)"),
          md("`count` is the number of **non-null** values: `latency_ms` shows 31. `tokens` and `cost_usd` mix two very different populations (tfidf = 0, llm > 0), so their mean describes neither. Group first:"),
          py('df.groupby("model")["latency_ms"].describe().round(1)'),
          ),
        S("percentiles — the tail matters", ["percentiles"],
          md("For latency, the median and the mean hide the tail. Ask for p90/p95/p99, which are the numbers in an SLO:"),
          py('df.loc[df["model"] == "llm", ["latency_ms"]].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(1)'),
          md("The median (50%) is always included, even if you leave it out of the list."),
          ),
        S("include / exclude — which dtypes", ["include", "exclude"],
          md("Text columns get a different summary: `unique` = number of distinct values, `top` = most common, `freq` = its count:"),
          py('df.describe(include="str")'),
          py('df.describe(include="all").iloc[:, [0, 5, 7, 8]]'),
          py('df.describe(include="number", exclude=["int64"]).round(3)'),
          md("Exclude the numbers to see only the text summary:"),
          py('df[["lang", "channel", "confidence"]].describe(exclude="number")'),
          ),
    ],
    gotchas=[
        "`describe` skips NaN silently. Always compare `count` with `len(df)`.",
        "`std` is the sample standard deviation (ddof=1).",
    ],
)

# ============================================================== drop_duplicates
drop_duplicates = dict(
    slug="drop_duplicates", file="20_drop_duplicates", tier="weekly", title="DataFrame.drop_duplicates", obj=pd.DataFrame.drop_duplicates,
    url=DOC + "pandas.DataFrame.drop_duplicates.html",
    what="Removes repeated rows. Rows count as duplicates when their values match in the chosen columns; the index is never compared.",
    ladder="Cleaning golden sets before evaluation (S5), deduplicating corpora before chunking or training (S10, S32: exact dedup before MinHash), and preventing train/test leakage (S22).",
    returns="A new `DataFrame` (or `None` with the deprecated `inplace=True`).",
    params={
        "subset": "column(s) that define a duplicate (default: all columns)",
        "keep": "`'first'`, `'last'`, or `False` (drop every copy)",
        "inplace": "**deprecated in 3.1** — reassign instead",
        "ignore_index": "renumber the result 0…n−1",
    },
    sections=[
        S("Default — all columns", [],
          md("Only exact copies are removed: T007 appears twice with identical values. The two T015 rows differ (different model), so both stay:"),
          py('''
out = df.drop_duplicates()
print(len(df), "→", len(out))
df[df.duplicated(keep=False)][["ticket_id", "model", "confidence"]]
'''),
          md("`df.duplicated()` is the companion: a boolean mask of the rows that *would* be dropped. Use it to inspect before deleting."),
          ),
        S("subset — what defines \"the same\"", ["subset"],
          md("For a gold-label table, one row per ticket is the rule, whichever model produced it:"),
          py('''
one_per_ticket = df.drop_duplicates(subset="ticket_id")
print(len(one_per_ticket))
one_per_ticket[one_per_ticket["ticket_id"] == "T015"][["ticket_id", "model"]]
'''),
          md("Same text = same ticket? Deduplicating on `text` catches copy-pasted tickets with different IDs, which is exact dedup for a corpus. Here no two IDs share a text, so the count matches the ticket-level dedup; on real support data it usually won't:"),
          py('len(df.drop_duplicates(subset=["text"])), len(df.drop_duplicates(subset=["text", "model"]))'),
          md("Columns must be hashable. A list column (after `str.split`) fails:"),
          py('df.assign(tag_list=df["tags"].str.split("|")).drop_duplicates()'),
          ),
        S("keep — which copy survives", ["keep"],
          md("`'last'` keeps the latest row. If rows are in time order, that's the newest prediction, here the llm re-run of T015:"),
          py('df.drop_duplicates(subset="ticket_id", keep="last").query("ticket_id == \'T015\'")[["ticket_id", "model", "confidence"]]'),
          md("`False` removes **every** row whose key repeats. That's useful to see which tickets were scored exactly once:"),
          py('''
once = df.drop_duplicates(subset="ticket_id", keep=False)
len(once), sorted(set(df["ticket_id"]) - set(once["ticket_id"]))
'''),
          ),
        S("ignore_index — renumber", ["ignore_index"],
          py('df.drop_duplicates(subset="ticket_id").index[5:9].tolist()'),
          py('df.drop_duplicates(subset="ticket_id", ignore_index=True).index[5:9].tolist()'),
          ),
        S("inplace — deprecated", ["inplace"],
          py('''
d = df.copy()
r = d.drop_duplicates(inplace=True)
print(r, len(d))
'''),
          md("Use `d = d.drop_duplicates()`."),
          ),
        S("Dedup before you split", [],
          md("A duplicate on both sides of a train/test split inflates test scores. That's leakage. Deduplicate first, or split by `ticket_id` (group-aware):"),
          py('''
shuffled = df.sample(frac=1, random_state=1)
train, test = shuffled.iloc[:24], shuffled.iloc[24:]
print("leaked ids:", sorted(set(train.ticket_id) & set(test.ticket_id)))
clean = df.drop_duplicates(subset="ticket_id").sample(frac=1, random_state=1)
train, test = clean.iloc[:24], clean.iloc[24:]
print("leaked ids:", sorted(set(train.ticket_id) & set(test.ticket_id)))
'''),
          ),
    ],
    gotchas=[
        "NaN values compare as equal for duplicate detection (unlike `NaN == NaN`).",
        "For near-duplicates (same text with small edits), `drop_duplicates` is not enough. That's the MinHash/LSH work in S32.",
    ],
)

# ============================================================== dropna
dropna = dict(
    slug="dropna", file="21_dropna", tier="weekly", title="DataFrame.dropna", obj=pd.DataFrame.dropna,
    url=DOC + "pandas.DataFrame.dropna.html",
    what="Removes rows (or columns) that contain missing values.",
    ladder="Keeping only labelled rows before computing metrics (S5), and dropping failed runs (timeouts with no latency) before latency stats (S20, S25).",
    returns="A new `DataFrame` (or `None` with the deprecated `inplace=True`).",
    params={
        "axis": "`0`/`'index'` drop rows · `1`/`'columns'` drop columns",
        "how": "`'any'` (default: drop if any NaN) or `'all'` (drop only if all NaN)",
        "thresh": "keep rows with **at least** this many non-NaN values",
        "subset": "only look at these columns (or rows, with `axis=1`)",
        "inplace": "**deprecated in 3.1** — reassign instead",
        "ignore_index": "renumber the result 0…n−1",
    },
    sections=[
        S("Default — drop any row with any NaN", [],
          md("Too aggressive here: it drops rows that are missing only `tags`, which is irrelevant for metrics:"),
          py('len(df), len(df.dropna())'),
          ),
        S("subset — only the columns that matter", ["subset"],
          md("For accuracy you need `gold`; for latency stats you need `latency_ms`. Drop by the column the metric needs:"),
          py('''
labelled = df.dropna(subset=["gold"])
print(len(labelled), (labelled["gold"] == labelled["pred"]).mean().round(3))
'''),
          py('df.dropna(subset=["latency_ms"]).groupby("model")["latency_ms"].median()'),
          ),
        S("how — any vs all", ["how"],
          py('''
m = df[["gold", "latency_ms", "tags"]]
print(len(m.dropna(how="any")), len(m.dropna(how="all")))
'''),
          md("No row is missing **all three**, so `how='all'` keeps all 32. Combined with `subset`, it means \"drop only if all of these are missing\":"),
          py('len(df.dropna(subset=["gold", "tags"], how="all"))'),
          ),
        S("thresh — at least n present", ["thresh"],
          md("Keep rows with at least 12 of the 13 columns filled, i.e. at most one missing value:"),
          py('len(df.dropna(thresh=12)), len(df.dropna(thresh=13))'),
          md("`thresh` and `how` can't be combined:"),
          py('df.dropna(thresh=12, how="any")'),
          ),
        S("axis — drop columns instead", ["axis"],
          md("Drop every column that has any missing value:"),
          py('df.dropna(axis=1).columns.tolist()'),
          md("With `axis=1`, `subset` names **rows** (index labels) to check:"),
          py('"latency_ms" in df.dropna(axis=1, subset=[0]).columns, "latency_ms" in df.dropna(axis=1, subset=[22]).columns'),
          md("Row 22 (T021) has a missing `latency_ms`, so checking only that row drops the `latency_ms` column; row 0 has no gaps, so checking it drops nothing."),
          ),
        S("ignore_index — renumber", ["ignore_index"],
          py('df.dropna(subset=["gold"], ignore_index=True).index[-3:].tolist()'),
          ),
        S("inplace — deprecated", ["inplace"],
          py('''
d = df.copy()
d.dropna(subset=["gold"], inplace=True)
len(d)
'''),
          ),
    ],
    gotchas=[
        "Report how many rows you dropped and why. \"Accuracy on 30 of 32 tickets (2 unlabelled)\" is honest; silently dividing by 30 is not.",
        "`isna().sum()` before `dropna` tells you what you're about to lose.",
    ],
)

# ============================================================== fillna
fillna = dict(
    slug="fillna", file="22_fillna", tier="weekly", title="DataFrame.fillna", obj=pd.DataFrame.fillna,
    url=DOC + "pandas.DataFrame.fillna.html",
    what="Replaces missing values with a value, or with per-column values.",
    ladder="Filling `tags` with `''` before string ops, treating a timeout latency as a penalty value in a benchmark (S25), and default values in feature columns (S22).",
    returns="A new `DataFrame` (or `None` with `inplace=True`).",
    intro="In pandas 3 the old `method='ffill'` argument is gone. Use `df.ffill()` / `df.bfill()` for forward/backward filling; both are shown at the end.",
    params={
        "value": "scalar, dict `{col: value}`, Series (by column name) or DataFrame (aligned)",
        "axis": "axis to fill along (`0`/`1`); matters for Series/DataFrame values",
        "inplace": "fill in place and return `None` (still supported for `fillna`)",
        "limit": "fill at most this many NaN per column",
    },
    sections=[
        S("value — one value for everything", ["value"],
          py('df[["ticket_id", "gold", "tags"]].fillna("missing").iloc[[8, 26, 31]]'),
          md("A text value in a float column doesn't fit that column's type. pandas 3.1 deprecates silently casting like that, and in a future version it will raise:"),
          py('df["latency_ms"].fillna("missing").iloc[[22]]'),
          md("So give each column a value of the right type, as in the next example."),
          ),
        S("value — a dict, per column (the usual form)", ["value"],
          py('''
filled = df.fillna({"tags": "", "gold": "UNLABELLED", "latency_ms": 30_000})
filled.loc[[22, 26, 31], ["ticket_id", "gold", "latency_ms", "tags"]]
'''),
          md("Here a timeout is counted as 30 s (the client timeout), so it **hurts** the latency stats instead of being ignored. That's a deliberate, documented benchmark choice. Compare the means:"),
          py('df["latency_ms"].mean().round(1), filled["latency_ms"].mean().round(1)'),
          md("You can also fill from a statistic of the column itself:"),
          py('df[["ticket_id", "latency_ms"]].fillna({"latency_ms": df["latency_ms"].median()}).iloc[[22]]'),
          md("The global median (640 ms) is far off for a tfidf request (~10 ms) and only roughly right for an llm one. That's why the next section fills per group."),
          ),
        S("value — group-aware filling", ["value"],
          md("Fill a missing latency with **its model's** median, not the global one. The llm and tfidf latencies differ by 70×. `fillna` with a Series aligned on the row index does it:"),
          py('''
med = df.groupby("model")["latency_ms"].transform("median")
df.assign(filled=df["latency_ms"].fillna(med)).iloc[[21, 22, 23]][["ticket_id", "model", "latency_ms", "filled"]]
'''),
          ),
        S("limit — fill at most n values", ["limit"],
          py('df[["tags"]].fillna("", limit=2)["tags"].isna().sum()'),
          md("Of the 4 missing tags, 2 were filled and 2 remain."),
          ),
        S("axis — direction for array-like values", ["axis"],
          md("`axis` matters with `ffill`/`bfill`, and when `value` is a frame or Series that should align along a given axis. With a scalar it makes no difference:"),
          py('df[["gold", "pred"]].iloc[[24, 25, 26]].fillna("x", axis=1)'),
          ),
        S("inplace — still allowed here", ["inplace"],
          md("Unlike most methods, `fillna` keeps `inplace` in pandas 3.1, because it can update values without copying:"),
          py('''
d = df.copy()
print(d.fillna({"tags": ""}, inplace=True))
d["tags"].isna().sum()
'''),
          ),
        S("ffill / bfill — instead of the removed method=", [],
          md("Carry the last known value forward, e.g. the last measured latency in a time series of requests:"),
          py('df["latency_ms"].iloc[19:24].ffill().tolist(), df["latency_ms"].iloc[19:24].bfill().tolist()'),
          py('df.fillna(method="ffill")'),
          ),
    ],
    gotchas=[
        "Filling labels with a fake class (`'UNLABELLED'`) and then computing accuracy counts those rows as errors. Drop them for metrics instead.",
        "Filling numeric NaN with 0 silently drags means down. Pick the value on purpose and write it in the README.",
    ],
)

# ============================================================== astype
astype = dict(
    slug="astype", file="23_astype", tier="weekly", title="DataFrame.astype", obj=pd.DataFrame.astype,
    url=DOC + "pandas.DataFrame.astype.html",
    what="Converts columns to another dtype: int, float, string, category, bool, nullable types and so on.",
    ladder="Shrinking memory on large datasets (`category`, `int32`, S32), fixing IDs read as numbers, and preparing label columns for training (S22).",
    returns="A new object with converted dtypes.",
    params={
        "dtype": "one dtype for all columns, or `{column: dtype}`",
        "copy": "**deprecated** — no effect under Copy-on-Write",
        "errors": "`'raise'` (default) or `'ignore'` (return the original on failure)",
    },
    sections=[
        S("dtype — one type for all columns", ["dtype"],
          py('df[["tokens", "confidence"]].astype("float32").dtypes'),
          ),
        S("dtype — per column", ["dtype"],
          py('''
t = df.astype({"model": "category", "lang": "category", "tokens": "int32"})
t.dtypes[["model", "lang", "tokens"]]
'''),
          md("`category` stores each distinct string once. On millions of rows with few distinct values (labels, languages, models) memory drops a lot:"),
          py('df[["model", "lang"]].memory_usage(deep=True).sum(), t[["model", "lang"]].memory_usage(deep=True).sum()'),
          md("An ordered category gives labels a real order (useful for severity levels or confidence buckets):"),
          py('''
order = pd.CategoricalDtype(["low", "medium", "high"], ordered=True)
s = pd.Series(["high", "low", "medium"]).astype(order)
s.sort_values().tolist(), (s > "low").tolist()
'''),
          ),
        S("Nullable types — ints with missing values", ["dtype"],
          md("`int64` can't hold NaN; the nullable `Int64` (capital I) can:"),
          py('df["latency_ms"].astype("int64")'),
          py('df["latency_ms"].astype("Int64").iloc[20:23]'),
          md("Floats with decimals can't be converted to integers safely:"),
          py('df["confidence"].astype("Int64")'),
          ),
        S("Strings and booleans", ["dtype"],
          py('df["tokens"].astype("str").head(3).tolist()'),
          md("Careful: `astype(bool)` on text makes every non-empty string `True`, including `'False'`:"),
          py('pd.Series(["True", "False", ""]).astype(bool).tolist()'),
          py('pd.Series(["True", "False"]).map({"True": True, "False": False}).tolist()'),
          ),
        S("errors — raise or ignore", ["errors"],
          py('pd.Series(["12", "8", "timeout"]).astype("int64")'),
          py('pd.Series(["12", "8", "timeout"]).astype("int64", errors="ignore").tolist()'),
          md("`errors='ignore'` returns the input **unchanged**, so nothing is converted. To convert what you can and turn the rest into NaN, use `pd.to_numeric(..., errors='coerce')`:"),
          py('pd.to_numeric(pd.Series(["12", "8", "timeout"]), errors="coerce").tolist()'),
          ),
        S("copy — deprecated", ["copy"],
          py('df["tokens"].astype("int32", copy=False).dtype'),
          ),
    ],
    gotchas=[
        "Changing a column of IDs from int to str after loading can't bring back lost leading zeros. Use `dtype=` at read time (file 01).",
        "Check `df.dtypes` after `astype`. It returns a new object; it doesn't change `df` unless you reassign.",
    ],
)

# ============================================================== rename
rename = dict(
    slug="rename", file="24_rename", tier="weekly", title="DataFrame.rename", obj=pd.DataFrame.rename,
    url=DOC + "pandas.DataFrame.rename.html",
    what="Renames columns and/or index labels using a dict or a function.",
    ladder="Making result tables readable before `to_markdown` (README tables), aligning column names before `merge`/`concat` (S5, S11), and adding prefixes to model-specific columns.",
    returns="A new `DataFrame` (or `None` with the deprecated `inplace=True`).",
    params={
        "mapper": "dict or function, used with `axis` to say what to rename",
        "index": "dict or function for index labels",
        "columns": "dict or function for column names",
        "axis": "which axis `mapper` targets: `'index'`/`0` or `'columns'`/`1`",
        "copy": "**deprecated** — no effect under Copy-on-Write",
        "inplace": "**deprecated in 3.1** — reassign instead",
        "level": "for MultiIndex: only rename labels in this level",
        "errors": "`'ignore'` (default) or `'raise'` if a key isn't found",
    },
    sections=[
        S("columns — the common case", ["columns"],
          py('df.rename(columns={"gold": "label", "pred": "prediction"})[["ticket_id", "label", "prediction"]].head(2)'),
          md("A function is applied to every name:"),
          py('df.rename(columns=str.upper).columns[:4].tolist()'),
          py('df[["confidence", "latency_ms"]].rename(columns=lambda c: f"tfidf_{c}").columns.tolist()'),
          ),
        S("index — rename row labels", ["index"],
          py('''
acc = df.dropna(subset=["gold"]).assign(c=lambda d: d.gold == d.pred).groupby("model")["c"].mean()
acc.to_frame().rename(index={"tfidf": "TF-IDF + LogReg", "llm": "LLM (Groq)"})
'''),
          ),
        S("mapper / axis — one mapping, choose the axis", ["mapper", "axis"],
          py('df.rename({"gold": "label"}, axis="columns").columns[5]'),
          py('df.head(2).rename({0: "first", 1: "second"}, axis="index").index.tolist()'),
          md("`mapper` plus `columns=` at the same time is an error:"),
          py('df.rename({"gold": "y"}, columns={"pred": "yhat"})'),
          ),
        S("errors — missing keys", ["errors"],
          md("By default an unknown key is silently ignored. That's a typo trap; `errors='raise'` catches it:"),
          py('df.rename(columns={"glod": "label"}).columns[5]'),
          py('df.rename(columns={"glod": "label"}, errors="raise")'),
          ),
        S("level — MultiIndex", ["level"],
          py('''
r = df.dropna(subset=["gold"]).groupby("model").agg({"confidence": ["mean", "max"]})
print(r.columns.tolist())
r.rename(columns={"mean": "avg"}, level=1).columns.tolist()
'''),
          ),
        S("copy / inplace — deprecated", ["copy", "inplace"],
          py('''
d = df.copy()
d.rename(columns={"gold": "label"}, inplace=True, copy=False)
"label" in d.columns
'''),
          ),
    ],
    gotchas=["To set *all* column names at once, assign `df.columns = [...]`; `rename` is for changing some of them."],
)

# ============================================================== drop
drop = dict(
    slug="drop", file="25_drop", tier="weekly", title="DataFrame.drop", obj=pd.DataFrame.drop,
    url=DOC + "pandas.DataFrame.drop.html",
    what="Removes rows or columns by **label**.",
    ladder="Dropping helper columns before saving (`correct`, `needs_review`), removing PII columns before sharing data (S12, S34), and dropping known-bad rows by ID.",
    returns="A new `DataFrame` (or `None` with the deprecated `inplace=True`).",
    params={
        "labels": "label(s) to drop; which axis is set by `axis`",
        "axis": "`0`/`'index'` rows (default) · `1`/`'columns'` columns",
        "index": "row label(s) to drop (alternative to `labels` + `axis=0`)",
        "columns": "column name(s) to drop (alternative to `labels` + `axis=1`)",
        "level": "for MultiIndex: drop labels at this level",
        "inplace": "**deprecated in 3.1** — reassign instead",
        "errors": "`'raise'` (default) or `'ignore'` missing labels",
    },
    sections=[
        S("columns — remove columns", ["columns"],
          md("Strip PII-like and internal columns before sharing a dataset:"),
          py('df.drop(columns=["text", "created_at", "tags"]).columns.tolist()'),
          ),
        S("index — remove rows by label", ["index"],
          md("Remove the second T007 (row label 7) after a manual check:"),
          py('len(df.drop(index=[7])), df.drop(index=[7])["ticket_id"].duplicated().sum()'),
          md("To drop rows **by condition**, filter instead: `df[~mask]` or `df.loc[~mask]`. `drop` works only with labels:"),
          py('len(df.drop(df[df["gold"].isna()].index))'),
          ),
        S("labels / axis — the older style", ["labels", "axis"],
          py('df.drop("tags", axis=1).shape, df.drop([0, 1], axis=0).shape'),
          ),
        S("errors — missing labels", ["errors"],
          py('df.drop(columns=["needs_review"])'),
          md("`errors='ignore'` is handy in cleanup code that may run on frames with or without a column:"),
          py('df.drop(columns=["needs_review", "tags"], errors="ignore").shape'),
          ),
        S("level — MultiIndex", ["level"],
          py('''
m = df.dropna(subset=["gold"]).set_index(["model", "lang"]).sort_index()
m.drop("banglish", level="lang").index.unique().tolist()
'''),
          ),
        S("inplace — deprecated", ["inplace"],
          py('''
d = df.copy()
d.drop(columns=["tags"], inplace=True)
d.shape
'''),
          ),
    ],
    gotchas=["Keeping a few columns is often clearer than dropping many: `df[['ticket_id', 'gold', 'pred']]`."],
)

SPECS = [describe, drop_duplicates, dropna, fillna, astype, rename, drop]
