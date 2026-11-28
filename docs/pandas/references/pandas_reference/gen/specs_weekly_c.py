import pandas as pd
from h import S, md, py, norun

DOC = "https://pandas.pydata.org/docs/reference/api/"
LAB = 'lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows'

# ============================================================== crosstab
crosstab = dict(
    slug="crosstab", file="32_crosstab", tier="weekly", title="pandas.crosstab", obj=pd.crosstab,
    url=DOC + "pandas.crosstab.html",
    what="Counts how often each combination of two (or more) factors occurs, as a table. With `values` + `aggfunc`, it aggregates instead of counting.",
    ladder="**The confusion matrix** (gold × pred) for every classifier you build (S1, S5, S22, S23, S33), plus judge-vs-human agreement tables for Cohen's κ (S11).",
    returns="A `DataFrame`.",
    params={
        "index": "values for the rows (Series/array, or a list of them)",
        "columns": "values for the columns (Series/array, or a list of them)",
        "values": "values to aggregate (needs `aggfunc`)",
        "rownames": "names for the row levels",
        "colnames": "names for the column levels",
        "aggfunc": "aggregation for `values` (e.g. `'mean'`); requires `values`",
        "margins": "add row/column totals",
        "margins_name": "label of the totals row/column (default `'All'`)",
        "dropna": "drop columns whose entries are all NaN",
        "normalize": "`True`/`'all'`, `'index'` (rows sum to 1), `'columns'` (columns sum to 1)",
    },
    sections=[
        S("index / columns — the confusion matrix", ["index", "columns"],
          py(LAB),
          py('pd.crosstab(lab["gold"], lab["pred"])'),
          md("The diagonal holds correct predictions; everything off it is an error. Rows = truth, columns = prediction. Example: 1 `technical` ticket was predicted `account`."),
          md("Lists of Series give hierarchical rows: a confusion matrix per model:"),
          py('pd.crosstab([lab["model"], lab["gold"]], lab["pred"])'),
          ),
        S("rownames / colnames — label the axes", ["rownames", "colnames"],
          py('pd.crosstab(lab["gold"], lab["pred"], rownames=["true"], colnames=["predicted"])'),
          ),
        S("margins / margins_name — totals", ["margins", "margins_name"],
          py('pd.crosstab(lab["gold"], lab["pred"], margins=True, margins_name="total")'),
          md("Row totals = support per class (how many of each true label); column totals = how often each label was predicted."),
          ),
        S("normalize — rates instead of counts", ["normalize"],
          md("`'index'`: each row sums to 1. The diagonal is then the **recall** per class:"),
          py('pd.crosstab(lab["gold"], lab["pred"], normalize="index").round(2)'),
          md("`'columns'`: each column sums to 1. The diagonal is the **precision** per class:"),
          py('pd.crosstab(lab["gold"], lab["pred"], normalize="columns").round(2)'),
          md("`True` / `'all'`: everything sums to 1, so the diagonal sum is accuracy:"),
          py('''
cm = pd.crosstab(lab["gold"], lab["pred"], normalize="all")
round(float(np.trace(cm.values)), 3)
'''),
          md("From the counts you can compute macro-F1 by hand, a good check of the S1 \"metrics written yourself\" task:"),
          py('''
c = pd.crosstab(lab["gold"], lab["pred"])
tp = np.diag(c)
prec = tp / c.sum(axis=0).values
rec = tp / c.sum(axis=1).values
f1 = 2 * prec * rec / (prec + rec)
pd.DataFrame({"precision": prec, "recall": rec, "f1": f1}, index=c.index).round(3).assign(macro_f1=round(f1.mean(), 3))
'''),
          ),
        S("values / aggfunc — aggregate instead of count", ["values", "aggfunc"],
          md("Mean confidence for each (gold, pred) cell. Are the mistakes made with low confidence? (They are, which is a good sign for the cascade.)"),
          py('pd.crosstab(lab["gold"], lab["pred"], values=lab["confidence"], aggfunc="mean").round(2)'),
          py('pd.crosstab(lab["gold"], lab["pred"], values=lab["confidence"])'),
          ),
        S("dropna — all-NaN columns", ["dropna"],
          md("Including the 2 unlabelled rows as their own row, by filling `gold` with a placeholder:"),
          py('pd.crosstab(df["gold"].fillna("?"), df["pred"])'),
          md("`dropna` matters with `values`. Column `q` below has only a NaN value, so all its cells are NaN. `dropna=True` (default) removes such all-NaN columns; `False` keeps them:"),
          py('''
x = pd.DataFrame({"a": ["x", "y", "y"], "b": ["p", "p", "q"], "v": [1.0, 2.0, np.nan]})
print(pd.crosstab(x["a"], x["b"], values=x["v"], aggfunc="mean"))
print(pd.crosstab(x["a"], x["b"], values=x["v"], aggfunc="mean", dropna=False))
'''),
          ),
        S("Agreement between two annotators (S11)", [],
          md("The same tool gives the judge-vs-human agreement table. Here a fake \"judge\" disagrees with gold on 4 of 30 rows (it says `billing`). Cohen's κ comes straight from the normalized table: observed agreement `po` minus chance agreement `pe`:"),
          py('''
judge = lab["gold"].copy()
judge[judge[judge != "billing"].index[:4]] = "billing"
print("disagreements:", (judge != lab["gold"]).sum())
t = pd.crosstab(lab["gold"], judge, normalize="all")
po = np.trace(t.values)
pe = (t.sum(axis=1).values * t.sum(axis=0).values).sum()
print("raw agreement", round(po, 3), " kappa", round((po - pe) / (1 - pe), 3))
'''),
          md("Raw agreement 0.867, but κ is lower because some agreement would happen by chance. S11's \"κ = 0.45\" question is about exactly this gap."),
          ),
    ],
    gotchas=[
        "`crosstab` takes Series/arrays, not column names. For column names on a DataFrame, use `pivot_table` or `df.value_counts([...]).unstack()`.",
        "Missing classes don't show up as rows or columns. Use Categorical inputs to force a full square matrix.",
    ],
)

# ============================================================== pivot_table
pivot_table = dict(
    slug="pivot_table", file="33_pivot_table", tier="weekly", title="DataFrame.pivot_table", obj=pd.DataFrame.pivot_table,
    url=DOC + "pandas.DataFrame.pivot_table.html",
    what="Builds a spreadsheet-style summary table: rows × columns, each cell an aggregate of `values`.",
    ladder="Ablation and benchmark tables: accuracy by model × language (S5), success rate by agent pattern × task type (S14), tokens/sec by engine × concurrency (S25).",
    returns="A `DataFrame`.",
    params={
        "values": "column(s) to aggregate",
        "index": "column(s) for the rows",
        "columns": "column(s) for the columns",
        "aggfunc": "function, string, list, or `{column: func}` (default `'mean'`)",
        "fill_value": "value for empty cells",
        "margins": "add `All` row/column totals",
        "dropna": "drop columns whose entries are all NaN; also exclude NaN keys",
        "margins_name": "label for the totals",
        "observed": "Categorical groupers: only observed categories (default `True`)",
        "sort": "sort the result keys",
        "**kwargs": "keyword arguments passed to `aggfunc`",
    },
    sections=[
        S("values / index / columns — the basic table", ["values", "index", "columns"],
          py(LAB),
          md("Accuracy (mean of `correct`) by model × language:"),
          py('lab.pivot_table(values="correct", index="model", columns="lang").round(3)'),
          md("The tf-idf baseline gets 0 of 2 Banglish tickets right. That's the case for routing Banglish to the LLM."),
          ),
        S("aggfunc — what goes in each cell", ["aggfunc"],
          py('lab.pivot_table(values="correct", index="model", columns="lang", aggfunc="size")'),
          md("Several functions give a column level per function:"),
          py('lab.pivot_table(values="correct", index="model", columns="lang", aggfunc=["mean", "size"]).round(2)'),
          md("A dict sets a function per value column:"),
          py('df.pivot_table(index="model", values=["latency_ms", "cost_usd"], aggfunc={"latency_ms": "median", "cost_usd": "sum"})'),
          ),
        S("**kwargs — arguments for aggfunc", ["**kwargs"],
          md("Extra keywords go to `aggfunc`. Here: p95 latency by model and channel:"),
          py('''
def pct(s, q):
    return s.quantile(q)
df.pivot_table(values="latency_ms", index="model", columns="channel", aggfunc=pct, q=0.95).round(0)
'''),
          ),
        S("fill_value — empty cells", ["fill_value"],
          py('lab.pivot_table(values="ticket_id", index="gold", columns="channel", aggfunc="count")'),
          py('lab[lab["model"] == "tfidf"].pivot_table(values="ticket_id", index="gold", columns="lang", aggfunc="count", fill_value=0)'),
          ),
        S("margins / margins_name — totals", ["margins", "margins_name"],
          md("The margin is computed on the underlying rows, not by averaging the cells, so it's the overall accuracy (24/30 = 0.8):"),
          py('lab.pivot_table(values="correct", index="model", columns="lang", margins=True, margins_name="overall").round(3)'),
          ),
        S("dropna — NaN keys and all-NaN columns", ["dropna"],
          md("With the unlabelled rows included, a NaN `gold` key is dropped by default:"),
          py('df.pivot_table(values="confidence", index="gold", columns="model", aggfunc="count")'),
          py('df.pivot_table(values="confidence", index="gold", columns="model", aggfunc="count", dropna=False)'),
          ),
        S("observed — Categorical keys", ["observed"],
          md("`returns` is a category with no rows. It shows up only with `observed=False`:"),
          py('''
c = lab.assign(gold=pd.Categorical(lab["gold"], categories=["account", "billing", "delivery", "technical", "returns"]))
print(c.pivot_table(values="ticket_id", index="gold", aggfunc="count"))
print(c.pivot_table(values="ticket_id", index="gold", aggfunc="count", observed=False))
'''),
          md("With `aggfunc='mean'` the empty category would be NaN, and `dropna=True` then removes it again. Counts (`'count'`, `'sum'`) keep it as 0. In pandas 3.1.1, `aggfunc='size'` with `observed=False` and no `columns` raises an `AttributeError`, which looks like a bug; use `'count'` on a column, as above:"),
          py('c.pivot_table(values="correct", index="gold", aggfunc="size", observed=False)'),
          ),
        S("sort — key order", ["sort"],
          py('df.pivot_table(values="confidence", index="channel", aggfunc="mean", sort=False).round(3)'),
          ),
    ],
    gotchas=[
        "`pivot_table` aggregates duplicates; `pivot` (without `_table`) only reshapes and raises on duplicates.",
        "The default `aggfunc` is the mean. If you wanted counts, say so (`'size'` or `'count'`).",
    ],
)

# ============================================================== transform
transform = dict(
    slug="transform", file="34_transform", tier="weekly", title="DataFrame.transform", obj=pd.DataFrame.transform,
    url=DOC + "pandas.DataFrame.transform.html",
    what="Applies a function and returns a result with **the same shape** as the input. Combined with `groupby`, it puts a group statistic on every row.",
    ladder="Per-group normalization (z-score of latency within each model), \"difference from the model's average\", and the group-aware `fillna` used in benchmarks (S20, S25).",
    returns="A `DataFrame` of the same length (it raises `ValueError` if the function changes the length).",
    params={
        "func": "function, string name, list of them, or `{column: func}`",
        "axis": "`0` apply to each column (default) · `1` apply to each row",
        "*args": "positional arguments for `func` (they come **after** `axis`)",
        "**kwargs": "keyword arguments for `func`",
    },
    sections=[
        S("func — one function", ["func"],
          py('''
num = df[["confidence", "latency_ms", "tokens"]]
num.transform(lambda s: (s - s.mean()) / s.std()).round(2).head(4)
'''),
          md("A string calls the method of that name:"),
          py('num.transform("rank").head(3)'),
          md("A list applies several functions, giving MultiIndex columns:"),
          py('df[["confidence"]].transform(["rank", lambda s: s - s.mean()]).round(3).head(3)'),
          md("A dict applies a different function per column (other columns are dropped):"),
          py('num.transform({"confidence": "rank", "tokens": "cumsum"}).head(3)'),
          ),
        S("Shape rule — no aggregation", ["func"],
          md("A reducing function (one value per column) is rejected:"),
          py('num.transform("mean")'),
          ),
        S("axis — per row", ["axis"],
          md("Each row is divided by its own maximum:"),
          py('df[["confidence", "cost_usd"]].assign(cost_usd=df["cost_usd"] * 1000).transform(lambda r: r / r.max(), axis=1).head(3).round(3)'),
          ),
        S("*args / **kwargs — extra arguments", ["*args", "**kwargs"],
          md("Positional arguments come **after** `axis`. Passing one positionally without `axis` makes pandas read it as the axis:"),
          py('''
def clip_scale(s, lo, hi=1.0):
    return s.clip(lo, hi) / hi
df[["confidence"]].transform(clip_scale, 0, 0.6).head(3)
'''),
          py('df[["confidence"]].transform(clip_scale, 0.6)'),
          py('df[["confidence"]].transform(clip_scale, lo=0.6, hi=0.9).round(3).head(3)'),
          ),
        S("groupby + transform — the everyday use", [],
          md("A group statistic broadcast back to every row: each request's latency compared with its model's median. That's how you find outliers *within* a model:"),
          py('''
med = df.groupby("model")["latency_ms"].transform("median")
out = df.assign(model_median=med, ratio=(df["latency_ms"] / med).round(2))
out.sort_values("ratio", ascending=False)[["ticket_id", "model", "latency_ms", "model_median", "ratio"]].head(4)
'''),
          md("Share of each model's total cost per request:"),
          py('df.assign(cost_share=df["cost_usd"] / df.groupby("model")["cost_usd"].transform("sum")).query("model == \'llm\'")["cost_share"].sum().round(6)'),
          md("`transform` vs `agg`: `agg` returns one row per group (2 rows), `transform` returns one value per original row (32):"),
          py('len(df.groupby("model")["latency_ms"].agg("median")), len(df.groupby("model")["latency_ms"].transform("median"))'),
          ),
    ],
    gotchas=[
        "Rows whose group key is NaN get NaN from `groupby(...).transform` (with the default `dropna=True`).",
        "Don't mutate the input inside `func`; return a new object.",
    ],
)

# ============================================================== to_markdown
to_markdown = dict(
    slug="to_markdown", file="35_to_markdown", tier="weekly", title="DataFrame.to_markdown", obj=pd.DataFrame.to_markdown,
    url=DOC + "pandas.DataFrame.to_markdown.html",
    what="Renders the DataFrame as a Markdown (or other text) table. It needs the `tabulate` package.",
    ladder="Every stage exits with a README number, plus the benchmark tables in the evidence packs (\"≥ 3 trade-offs\"). Generating them from the DataFrame keeps the README in sync with the data.",
    returns="The table as a `str` (or `None` when writing to `buf`).",
    params={
        "buf": "file path or buffer to write to; `None` returns the string",
        "mode": "file mode when `buf` is a path (`'wt'` overwrite, `'at'` append)",
        "index": "include the index column",
        "storage_options": "options for remote storage",
        "**kwargs": "passed to `tabulate`: `tablefmt`, `floatfmt`, `headers`, `colalign`, …",
    },
    sections=[
        S("Default", [],
          py('''
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d.gold == d.pred)
report = lab.groupby("model").agg(n=("correct", "size"), accuracy=("correct", "mean"), p50_ms=("latency_ms", "median")).round(3)
print(report.to_markdown())
'''),
          ),
        S("index — hide the index", ["index"],
          py('print(report.reset_index().to_markdown(index=False))'),
          ),
        S("**kwargs — tabulate options", ["**kwargs"],
          md("`floatfmt` formats numbers (`'.1%'` gives percentages), and `colalign` aligns columns:"),
          py('print(report.reset_index().to_markdown(index=False, floatfmt=(".0f", ".0f", ".1%", ".0f"), colalign=("left", "right", "right", "right")))'),
          md("`tablefmt` switches the format. The default is `'pipe'` (GitHub-compatible Markdown, shown above); others include `'github'`, `'grid'`, `'simple'`, `'latex'` and `'html'`:"),
          py('print(report.to_markdown(tablefmt="grid"))'),
          py('print(report.to_markdown(tablefmt="latex"))'),
          md("`headers` replaces the column names:"),
          py('print(report.to_markdown(headers=["model", "N", "Acc", "p50 (ms)"]))'),
          ),
        S("buf / mode — write into a README", ["buf", "mode"],
          py('''
with open("README_results.md", "w") as f:
    f.write("## Results\\n\\n")
report.to_markdown("README_results.md", mode="at")
print(open("README_results.md").read())
'''),
          ),
        S("storage_options — remote files", ["storage_options"],
          md("Options for `fsspec` when `buf` is a remote URL. Not run here:"),
          norun('report.to_markdown("s3://reports/run-42.md", storage_options={"anon": False})'),
          ),
    ],
    gotchas=[
        "`ImportError: Missing optional dependency 'tabulate'` means you need `pip install tabulate`.",
        "Round before rendering (`.round(3)`), or pass `floatfmt`. Unrounded floats make unreadable READMEs.",
    ],
)

# ============================================================== to_dict
to_dict = dict(
    slug="to_dict", file="36_to_dict", tier="weekly", title="DataFrame.to_dict", obj=pd.DataFrame.to_dict,
    url=DOC + "pandas.DataFrame.to_dict.html",
    what="Converts a DataFrame to Python dicts/lists in one of several shapes.",
    ladder="Turning rows into request payloads or prompt variables (`orient='records'`, S3/S13), building label↔ID maps for training (S22/S23), and sending results to JSON APIs.",
    returns="A `dict`, or a `list` of dicts for `orient='records'`.",
    params={
        "orient": "`'dict'` (default), `'list'`, `'series'`, `'split'`, `'tight'`, `'records'`, `'index'`",
        "into": "mapping class (or instance, for `defaultdict`) to build",
        "index": "include the index (only for `'split'` / `'tight'`)",
    },
    sections=[
        S("orient — the shape", ["orient"],
          py('s = df[["ticket_id", "pred", "confidence"]].head(2)'),
          md("`'records'`, one dict per row, is the one you'll use most: rows as JSON-ready objects:"),
          py('s.to_dict(orient="records")'),
          md("Feeding rows into a prompt template:"),
          py('''
tmpl = "Ticket {ticket_id}: model said {pred} ({confidence:.0%})"
[tmpl.format(**r) for r in s.to_dict("records")]
'''),
          md("All the other shapes, for comparison:"),
          py('''
for o in ["dict", "list", "split", "index"]:
    print(f"{o:6}", s.to_dict(orient=o))
'''),
          py('s.to_dict(orient="tight")'),
          py('type(s.to_dict(orient="series")["pred"])'),
          md("`'index'` keyed by a meaningful index makes a lookup table:"),
          py('df.drop_duplicates("ticket_id").set_index("ticket_id")[["gold"]].head(3).to_dict(orient="index")'),
          md("For a simple key → value map, use a Series:"),
          py('label2id = {l: i for i, l in enumerate(sorted(df["gold"].dropna().unique()))}\nlabel2id'),
          ),
        S("into — which mapping type", ["into"],
          md("`defaultdict` must be passed as an **instance**:"),
          py('''
from collections import OrderedDict, defaultdict
print(type(s.to_dict(into=OrderedDict)))
print(s.to_dict("records", into=defaultdict(list))[0])
'''),
          py('s.to_dict(into=defaultdict)'),
          ),
        S("index — drop the index from split/tight", ["index"],
          py('s.to_dict(orient="split", index=False)'),
          py('s.to_dict(orient="records", index=False)'),
          ),
    ],
    gotchas=[
        "Values come back as NumPy scalars in some versions or dtypes. `json.dumps` can fail on `np.int64`; use `df.to_json` for JSON output, or convert with `.item()`.",
        "NaN stays `nan` (a float), not `None`.",
    ],
)

# ============================================================== reset_index
reset_index = dict(
    slug="reset_index", file="37_reset_index", tier="weekly", title="DataFrame.reset_index", obj=pd.DataFrame.reset_index,
    url=DOC + "pandas.DataFrame.reset_index.html",
    what="Moves the index back into normal column(s) and gives a fresh 0…n−1 index, or just discards the old index with `drop=True`.",
    ladder="Right after `groupby(...).agg(...)` to get a flat table for `merge`/`to_csv`/`to_markdown`, and after filters or sorts to renumber rows (S5, S11, S25 result tables).",
    returns="A new `DataFrame` (or `None` with the deprecated `inplace=True`).",
    params={
        "level": "only reset these index level(s) (MultiIndex)",
        "drop": "`True` = discard the index instead of turning it into a column",
        "inplace": "**deprecated in 3.1** — reassign instead",
        "col_level": "with MultiIndex columns: which column level gets the index names",
        "col_fill": "with MultiIndex columns: how to fill the other column levels",
        "allow_duplicates": "allow the new column to have the same name as an existing one",
        "names": "new name(s) for the column(s) created from the index",
    },
    sections=[
        S("Default — index becomes a column", [],
          py(LAB),
          py('''
g = lab.groupby(["model", "lang"])[["correct"]].mean().round(3)
print(g)
g.reset_index()
'''),
          md("A **Series** has `reset_index` too (it returns a DataFrame), but it takes `name=` for the values column instead of `names=`:"),
          py('lab.groupby("model")["correct"].mean().reset_index(name="accuracy")'),
          ),
        S("drop — discard the old index", ["drop"],
          md("After filtering, the index has gaps. `drop=True` renumbers without adding an `index` column:"),
          py('lab.sort_values("confidence").head(3)[["ticket_id", "confidence"]].reset_index(drop=True)'),
          py('lab.sort_values("confidence").head(2)[["ticket_id"]].reset_index()'),
          ),
        S("level — reset only some levels", ["level"],
          py('g.reset_index(level="lang")'),
          ),
        S("names — rename while resetting", ["names"],
          py('g.reset_index(names=["model_name", "language"]).head(2)'),
          ),
        S("allow_duplicates — name clashes", ["allow_duplicates"],
          md("If a column with the index's name already exists, resetting fails, unless you allow the duplicate (which is rarely a good idea):"),
          py('''
t = lab.set_index("model", drop=False)[["model", "correct"]]
t.reset_index()
'''),
          py('t.reset_index(allow_duplicates=True).columns.tolist()'),
          ),
        S("col_level / col_fill — MultiIndex columns", ["col_level", "col_fill"],
          md("After an `agg` with lists, columns have two levels. `col_level` and `col_fill` decide where the index name goes:"),
          py('''
m = lab.groupby("model").agg({"confidence": ["mean", "max"]}).round(2)
print(m.reset_index().columns.tolist())
print(m.reset_index(col_level=1).columns.tolist())
print(m.reset_index(col_level=1, col_fill="key").columns.tolist())
'''),
          md("Often simpler: flatten the column names first with `m.columns = ['_'.join(c) for c in m.columns]`."),
          ),
        S("inplace — deprecated", ["inplace"],
          py('''
d = g.copy()
d.reset_index(inplace=True)
d.columns.tolist()
'''),
          ),
    ],
    gotchas=["`groupby(..., as_index=False)` avoids needing `reset_index` at all."],
)

# ============================================================== nlargest
nlargest = dict(
    slug="nlargest", file="38_nlargest", tier="weekly", title="DataFrame.nlargest", obj=pd.DataFrame.nlargest,
    url=DOC + "pandas.DataFrame.nlargest.html",
    what="Returns the `n` rows with the largest values in the given column(s). It's faster than sorting everything. `nsmallest` is the mirror.",
    ladder="Slowest requests (S20), most expensive calls (S20 cost), top-k retrieval scores (S7, S18), and the least confident predictions for review (`nsmallest`).",
    returns="A `DataFrame` with `n` rows (or more with `keep='all'` and ties).",
    params={
        "n": "number of rows to return",
        "columns": "column name, or list (later columns break ties)",
        "keep": "ties at the cut-off: `'first'`, `'last'`, or `'all'` (keep every tied row)",
    },
    sections=[
        S("n / columns — top rows", ["n", "columns"],
          py('df.nlargest(3, "latency_ms")[["ticket_id", "model", "latency_ms"]]'),
          md("`nsmallest` for the least confident predictions:"),
          py('df.nsmallest(3, "confidence")[["ticket_id", "pred", "confidence"]]'),
          md("A list of columns breaks ties: highest confidence, then highest tokens:"),
          py('df.nlargest(3, ["confidence", "tokens"])[["ticket_id", "confidence", "tokens"]]'),
          md("Only numeric columns work; text columns raise:"),
          py('df.nlargest(3, "text")'),
          ),
        S("keep — ties at the cut-off", ["keep"],
          md("Several tfidf requests have the same latency (12 ms). Which ones you get at the edge depends on `keep`:"),
          py('df[df["model"] == "tfidf"].nlargest(2, "latency_ms")[["ticket_id", "latency_ms"]]'),
          py('df[df["model"] == "tfidf"].nlargest(2, "latency_ms", keep="last")[["ticket_id", "latency_ms"]]'),
          py('df[df["model"] == "tfidf"].nlargest(2, "latency_ms", keep="all")[["ticket_id", "latency_ms"]]'),
          md("`keep='all'` can return more than `n` rows. That's the honest answer when values tie."),
          ),
        S("Top-n per group", [],
          py('df.groupby("model", group_keys=False)[["ticket_id", "model", "cost_usd"]].apply(lambda g: g.nlargest(2, "cost_usd"))'),
          ),
    ],
    gotchas=["NaN values are never included in the result."],
)

SPECS = [crosstab, pivot_table, transform, to_markdown, to_dict, reset_index, nlargest]
