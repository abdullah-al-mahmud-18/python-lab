import pandas as pd
from h import S, md, py, norun

DOC = "https://pandas.pydata.org/docs/reference/api/"
LAB = 'lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows'

# ============================================================== cut
cut = dict(
    slug="cut", file="45_cut", tier="less", title="pandas.cut", obj=pd.cut,
    url=DOC + "pandas.cut.html",
    what="Puts numeric values into bins **you choose** (fixed edges or equal-width bins), returning which bin each value falls in.",
    ladder="**Calibration** (S5: B2 Calibration): bucket predictions by confidence and compare each bucket's accuracy with its mean confidence. Also latency bands for SLOs (S21) and length buckets for chunk-size studies (S10).",
    returns="A Categorical Series (or array) of bins; with `retbins=True`, also the bin edges.",
    params={
        "x": "1-D numeric array or Series",
        "bins": "int (equal-width bins), list of edges, or an `IntervalIndex`",
        "right": "bins include their right edge `(a, b]` (default) or left edge `[a, b)`",
        "labels": "names for the bins, or `False` to return integer bin codes",
        "retbins": "also return the bin edges",
        "precision": "decimal places used in the bin labels",
        "include_lowest": "make the first bin include its left edge",
        "duplicates": "`'raise'` or `'drop'` when edges repeat",
        "ordered": "whether the resulting categorical is ordered",
    },
    sections=[
        S("x / bins — explicit edges", ["x", "bins"],
          py(LAB),
          py('pd.cut(lab["confidence"], bins=[0, 0.6, 0.8, 1.0]).value_counts(sort=False)'),
          md("The calibration table: in each confidence bucket, is accuracy close to the average confidence?"),
          py('''
lab["bucket"] = pd.cut(lab["confidence"], bins=[0, 0.6, 0.7, 0.8, 0.9, 1.0])
cal = lab.groupby("bucket", observed=True).agg(n=("correct", "size"), mean_conf=("confidence", "mean"), accuracy=("correct", "mean")).round(3)
cal
'''),
          md("This toy model is **over-confident below 0.6** (55% confidence, 14% accuracy) and **under-confident above it** (every prediction above 0.6 is right). With only 3–10 items per bucket, treat it as an illustration; S5 needs a bigger golden set and CIs per bucket."),
          md("Expected Calibration Error (ECE) = the size-weighted gap between accuracy and confidence:"),
          py('round(float((cal["n"] / cal["n"].sum() * (cal["accuracy"] - cal["mean_conf"]).abs()).sum()), 3)'),
          md("An int `bins` gives equal-width bins between the min and the max (the range is widened by 0.1% so the min is included):"),
          py('pd.cut(lab["confidence"], bins=3).value_counts(sort=False)'),
          md("An `IntervalIndex` defines exact bins. Values outside every bin become NaN:"),
          py('pd.cut(pd.Series([0.3, 0.75, 0.95]), bins=pd.IntervalIndex.from_tuples([(0.5, 0.8), (0.8, 1.0)])).tolist()'),
          ),
        S("labels — readable names or integer codes", ["labels"],
          py('pd.cut(lab["confidence"], bins=[0, 0.6, 0.8, 1.0], labels=["low", "mid", "high"]).value_counts(sort=False)'),
          md("`labels=False` returns the bin number. That's useful as a model feature or an array index:"),
          py('pd.cut(lab["confidence"], bins=[0, 0.6, 0.8, 1.0], labels=False).head(5).tolist()'),
          ),
        S("right / include_lowest — edge handling", ["right", "include_lowest"],
          md("Is 0.6 in the first or the second bucket? It depends on `right`:"),
          py('''
v = pd.Series([0.6, 0.8])
pd.cut(v, [0, 0.6, 0.8, 1.0]).tolist(), pd.cut(v, [0, 0.6, 0.8, 1.0], right=False).tolist()
'''),
          md("With right-closed bins, a value exactly at the lowest edge falls outside, unless `include_lowest=True`:"),
          py('pd.cut(pd.Series([0.0, 0.5]), [0, 0.6, 1.0]).tolist(), pd.cut(pd.Series([0.0, 0.5]), [0, 0.6, 1.0], include_lowest=True).tolist()'),
          ),
        S("retbins / precision — edges and label formatting", ["retbins", "precision"],
          py('''
cats, edges = pd.cut(lab["latency_ms"].dropna(), bins=4, retbins=True)
edges.round(1)
'''),
          py('pd.cut(lab["confidence"], bins=3, precision=1).cat.categories.tolist()'),
          ),
        S("duplicates — repeated edges", ["duplicates"],
          py('pd.cut(lab["confidence"], bins=[0, 0.5, 0.5, 1.0])'),
          py('pd.cut(lab["confidence"], bins=[0, 0.5, 0.5, 1.0], duplicates="drop").cat.categories.tolist()'),
          ),
        S("ordered — ordered categories", ["ordered"],
          md("By default the result is an **ordered** categorical, so comparisons work. `ordered=False` (only allowed with `labels`) makes it unordered, and repeated labels are then allowed:"),
          py('''
b = pd.cut(lab["confidence"], bins=[0, 0.6, 0.8, 1.0], labels=["low", "mid", "high"])
(b > "low").sum()
'''),
          py('pd.cut(lab["confidence"], bins=[0, 0.6, 0.8, 1.0], labels=["review", "auto", "auto"], ordered=False).value_counts()'),
          ),
    ],
    gotchas=[
        "`cut` = bins of equal **width** or your own edges; `qcut` = bins with equal **counts** (file 46).",
        "Group by a `cut` result with `observed=True` (the default) to skip empty buckets.",
    ],
)

# ============================================================== qcut
qcut = dict(
    slug="qcut", file="46_qcut", tier="less", title="pandas.qcut", obj=pd.qcut,
    url=DOC + "pandas.qcut.html",
    what="Puts values into bins with (roughly) **equal numbers of rows**, using quantiles. Quartiles, deciles and so on.",
    ladder="Equal-mass calibration bins (S5), latency/length quartiles for slicing metrics (\"is accuracy worse on long tickets?\"), and cost deciles per tenant (S20).",
    returns="A Categorical Series (or array); with `retbins=True`, also the edges.",
    params={
        "x": "1-D numeric array or Series",
        "q": "number of quantiles (4 = quartiles) or a list of quantiles like `[0, .5, .9, 1]`",
        "labels": "names for the bins, or `False` for integer codes",
        "retbins": "also return the bin edges",
        "precision": "decimal places used in the bin labels",
        "duplicates": "`'raise'` or `'drop'` when quantile edges repeat (many tied values)",
    },
    sections=[
        S("x / q — equal-count bins", ["x", "q"],
          py(LAB),
          py('pd.qcut(lab["confidence"], q=4).value_counts(sort=False)'),
          md("Compare with `cut(bins=4)`, which gives equal widths and very unequal counts:"),
          py('pd.cut(lab["confidence"], bins=4).value_counts(sort=False)'),
          md("Custom quantiles: bottom half, next 40%, top 10%:"),
          py('pd.qcut(lab["confidence"], q=[0, 0.5, 0.9, 1.0]).value_counts(sort=False)'),
          ),
        S("labels — named quantiles", ["labels"],
          md("Is accuracy worse on long tickets? Split by text-length quartiles:"),
          py('''
lab["len_q"] = pd.qcut(lab["text"].str.len(), q=4, labels=["Q1 short", "Q2", "Q3", "Q4 long"])
lab.groupby("len_q", observed=True)["correct"].agg(["mean", "size"]).round(2)
'''),
          py('pd.qcut(lab["confidence"], q=4, labels=False).head(5).tolist()'),
          ),
        S("retbins / precision — the edges", ["retbins", "precision"],
          py('''
cats, edges = pd.qcut(lab["confidence"], q=4, retbins=True)
edges
'''),
          py('pd.qcut(lab["confidence"], q=4, precision=1).cat.categories.tolist()'),
          ),
        S("duplicates — many tied values", ["duplicates"],
          md("`tokens` is 0 for every tfidf row, so several quantile edges are all 0, and that raises:"),
          py('pd.qcut(df["tokens"], q=4)'),
          py('pd.qcut(df["tokens"], q=4, duplicates="drop").value_counts(sort=False)'),
          md("With `'drop'` you get fewer bins than you asked for. Check before reporting \"quartiles\"."),
          ),
    ],
    gotchas=["Equal counts ≠ equal widths: a qcut bin can be very wide or very narrow."],
)

# ============================================================== melt
melt = dict(
    slug="melt", file="47_melt", tier="less", title="DataFrame.melt", obj=pd.DataFrame.melt,
    url=DOC + "pandas.DataFrame.melt.html",
    what="Reshapes a **wide** table (one column per metric/model) into a **long** table (one row per observation): the opposite of `pivot_table`.",
    ladder="Benchmark and ablation tables: wide is good for a README, long is what plotting libraries and `groupby` want (S14, S25, S31 leaderboards).",
    returns="A long-format `DataFrame`.",
    params={
        "id_vars": "column(s) that identify a row (kept as they are)",
        "value_vars": "columns to unpivot (default: all except `id_vars`)",
        "var_name": "name of the new column holding the old column names",
        "value_name": "name of the new column holding the values",
        "col_level": "for MultiIndex columns: which level to melt",
        "ignore_index": "`True` new 0…n−1 index · `False` keep the original index (repeated)",
    },
    sections=[
        S("id_vars / value_vars — what stays, what unpivots", ["id_vars", "value_vars"],
          py(LAB),
          py('''
wide = lab.pivot_table(values="correct", index="lang", columns="model").round(3).reset_index()
wide
'''),
          py('wide.melt(id_vars="lang", value_vars=["llm", "tfidf"])'),
          md("Leaving out `value_vars` unpivots every other column:"),
          py('df[["ticket_id", "confidence", "latency_ms"]].head(2).melt(id_vars="ticket_id")'),
          ),
        S("var_name / value_name — name the new columns", ["var_name", "value_name"],
          py('wide.melt(id_vars="lang", var_name="model", value_name="accuracy")'),
          md("The long form is easy to aggregate and to plot (one line per model):"),
          py('wide.melt(id_vars="lang", var_name="model", value_name="accuracy").groupby("model")["accuracy"].mean().round(3)'),
          ),
        S("ignore_index — keep the original index", ["ignore_index"],
          py('df[["ticket_id", "confidence", "tokens"]].head(2).melt(id_vars="ticket_id", ignore_index=False)'),
          ),
        S("col_level — MultiIndex columns", ["col_level"],
          py('''
m = lab.groupby("model").agg({"confidence": ["mean", "max"]}).round(2)
print(m)
m.melt(col_level=1)
'''),
          ),
    ],
    gotchas=["`melt` → long; `pivot_table` / `pivot` → wide. A round trip should give back the original table, which is a good test."],
)

# ============================================================== get_dummies
get_dummies = dict(
    slug="get_dummies", file="48_get_dummies", tier="less", title="pandas.get_dummies", obj=pd.get_dummies,
    url=DOC + "pandas.get_dummies.html",
    what="One-hot encodes categorical columns: one 0/1 (or True/False) column per category.",
    ladder="Adding metadata features (channel, language) next to TF-IDF features in the S1/S22 baselines, and multi-label targets from tags (with `str.get_dummies`).",
    returns="A `DataFrame` of indicator columns (plus the untouched columns, for DataFrame input).",
    params={
        "data": "Series or DataFrame to encode",
        "prefix": "prefix(es) for the new column names (str, list or dict)",
        "prefix_sep": "separator between prefix and category (default `'_'`)",
        "dummy_na": "add a column marking NaN",
        "columns": "which columns to encode (default: all text/category columns)",
        "sparse": "return sparse columns (memory-saving for many categories)",
        "drop_first": "drop the first category (avoids collinearity in linear models)",
        "dtype": "dtype of the new columns (default `bool`)",
    },
    sections=[
        S("data — a Series", ["data"],
          py('pd.get_dummies(df["channel"]).head(4)'),
          ),
        S("columns / prefix / prefix_sep — on a DataFrame", ["columns", "prefix", "prefix_sep"],
          md("By default every text column is encoded, which is a disaster for `text` and `ticket_id`. Always pass `columns`:"),
          py('pd.get_dummies(df[["ticket_id", "text", "lang"]]).shape'),
          py('pd.get_dummies(df[["ticket_id", "channel", "lang", "confidence"]], columns=["channel", "lang"]).head(3)'),
          py('pd.get_dummies(df[["channel", "lang"]], prefix={"channel": "ch", "lang": "lg"}, prefix_sep=":").columns.tolist()'),
          ),
        S("dtype — 0/1 instead of True/False", ["dtype"],
          md("Most ML libraries want numbers:"),
          py('pd.get_dummies(df["lang"], dtype="int8").head(3)'),
          ),
        S("drop_first — avoid redundant columns", ["drop_first"],
          md("With k categories, k−1 columns carry all the information. Linear models with an intercept need this to avoid perfect collinearity:"),
          py('pd.get_dummies(df["channel"], drop_first=True, dtype=int).head(3)'),
          ),
        S("dummy_na — encode missing as a category", ["dummy_na"],
          py('pd.get_dummies(df["gold"], dummy_na=True, dtype=int).iloc[[0, 26, 31]]'),
          ),
        S("sparse — many categories", ["sparse"],
          md("For high-cardinality columns most cells are 0. Sparse columns store only the non-zero entries:"),
          py('''
d = pd.get_dummies(df["ticket_id"], dtype=int)
s = pd.get_dummies(df["ticket_id"], dtype=int, sparse=True)
d.memory_usage().sum(), s.memory_usage().sum()
'''),
          ),
        S("Multi-label tags — str.get_dummies", [],
          md("For pipe-separated multi-labels, the `.str` version splits and encodes in one step, giving a multi-hot target matrix:"),
          py('df["tags"].str.get_dummies(sep="|").head(4)'),
          ),
    ],
    gotchas=[
        "Categories seen at training time but missing at inference time give **different columns**. For real models, use scikit-learn's `OneHotEncoder(handle_unknown='ignore')`, fitted on training data only.",
    ],
)

# ============================================================== set_index
set_index = dict(
    slug="set_index", file="49_set_index", tier="less", title="DataFrame.set_index", obj=pd.DataFrame.set_index,
    url=DOC + "pandas.DataFrame.set_index.html",
    what="Makes one or more columns the row index (labels), so `loc`, `join` and alignment work by those keys.",
    ladder="Indexing results by `ticket_id` or `run_id` for fast lookups and safe alignment, and building time-indexed frames for `resample` (S20).",
    returns="A new `DataFrame` (or `None` with the deprecated `inplace=True`).",
    params={
        "keys": "column label(s), or arrays/Series to use as the index",
        "drop": "remove the column(s) after making them the index",
        "append": "add to the existing index (making a MultiIndex)",
        "inplace": "**deprecated in 3.1** — reassign instead",
        "verify_integrity": "**deprecated since 3.0** — check `result.index.is_unique` instead",
    },
    sections=[
        S("keys — one or more columns", ["keys"],
          py('''
u = df.drop_duplicates(subset="ticket_id", keep="last")
t = u.set_index("ticket_id")
t.loc[["T006", "T015"], ["gold", "pred", "model"]]
'''),
          py('df.set_index(["model", "ticket_id"]).sort_index().loc["llm"].head(3)[["pred", "confidence"]]'),
          md("An array or Series can be the index too:"),
          py('df.set_index(pd.to_datetime(df["created_at"]))[["ticket_id"]].head(2)'),
          ),
        S("drop — keep the column too", ["drop"],
          py('df.set_index("ticket_id", drop=False)[["ticket_id", "pred"]].head(2)'),
          ),
        S("append — add a level", ["append"],
          py('df.set_index("model").set_index("lang", append=True).index[:3].tolist()'),
          ),
        S("verify_integrity — deprecated; check uniqueness yourself", ["verify_integrity"],
          md("A key index should be unique. The deprecated flag still works:"),
          py('df.set_index("ticket_id", verify_integrity=True)'),
          md("The recommended way is to check explicitly:"),
          py('''
idx = df.set_index("ticket_id").index
idx.is_unique, idx[idx.duplicated()].tolist()
'''),
          ),
        S("inplace — deprecated", ["inplace"],
          py('''
d = df.copy()
d.set_index("ticket_id", inplace=True)
d.index.name
'''),
          ),
    ],
    gotchas=["`reset_index` (file 37) undoes `set_index`."],
)

# ============================================================== where
where = dict(
    slug="where", file="50_where", tier="less", title="DataFrame.where", obj=pd.DataFrame.where,
    url=DOC + "pandas.DataFrame.where.html",
    what="Keeps values where a condition is `True` and replaces the rest (with NaN by default). `mask` is the mirror: it replaces where the condition is `True`.",
    ladder="Capping or blanking values: hide predictions under the abstention threshold (S5 \"confidence + abstention\"), clamp latency outliers for plots, and mask cells in reports.",
    returns="A new object of the same shape.",
    params={
        "cond": "boolean Series/DataFrame/array, or a callable returning one",
        "other": "replacement where `cond` is `False` (scalar, Series, DataFrame, or callable)",
        "inplace": "modify in place (still supported for `where`)",
        "axis": "alignment axis when `other` is a Series",
        "level": "alignment level for MultiIndex",
    },
    sections=[
        S("cond — keep where True", ["cond"],
          md("Abstention: keep the prediction only when confidence ≥ 0.6; otherwise NaN means \"no answer, send to a human\":"),
          py('''
answered = df["pred"].where(df["confidence"] >= 0.6)
answered.isna().sum(), answered.head(7).tolist()
'''),
          md("A callable condition fits method chains:"),
          py('df["latency_ms"].where(lambda s: s < 800).isna().sum()'),
          ),
        S("other — replacement values", ["other"],
          py('df["pred"].where(df["confidence"] >= 0.6, other="HUMAN_REVIEW").value_counts().head(3)'),
          md("`other` can be another Series, which gives an element-wise choice. Clamp latency at 800 ms for a plot:"),
          py('df["latency_ms"].where(df["latency_ms"] <= 800, 800).max()'),
          md("`mask` is the inverse, often easier to read:"),
          py('df["latency_ms"].mask(df["latency_ms"] > 800, 800).max()'),
          md("For plain clamping, `clip` is the simplest: `df['latency_ms'].clip(upper=800)`."),
          ),
        S("Coverage vs accuracy — the abstention trade-off", [],
          md("Raising the threshold answers fewer tickets more accurately. That's the S3 cascade threshold choice:"),
          py('''
lab = df.dropna(subset=["gold"])
rows = []
for thr in [0.0, 0.6, 0.7, 0.8]:
    a = lab["pred"].where(lab["confidence"] >= thr)
    kept = a.notna()
    rows.append({"threshold": thr, "coverage": kept.mean(), "accuracy_on_answered": (a[kept] == lab["gold"][kept]).mean()})
pd.DataFrame(rows).round(3)
'''),
          ),
        S("axis / level — aligning a Series `other`", ["axis", "level"],
          md("When `other` is a Series and the frame has several columns, `axis` says how the Series lines up. `axis=1` matches the Series index to the **columns**, so each column's missing cells get that column's median:"),
          py('''
num = df[["latency_ms", "confidence"]].iloc[20:24]
num.where(num.notna(), num.median(), axis=1)
'''),
          md("`level` does the same alignment for one level of a MultiIndex; it's rarely needed."),
          py('''
mi = df.set_index(["model", "ticket_id"])[["confidence"]].head(3)
mi.where(mi > 0.8, pd.Series({"tfidf": 0.0, "llm": -1.0}), axis=0, level="model")
'''),
          ),
        S("inplace — supported", ["inplace"],
          py('''
d = df[["confidence"]].copy()
d.where(d >= 0.6, 0.0, inplace=True)
(d["confidence"] == 0).sum()
'''),
          ),
    ],
    gotchas=[
        "`where` keeps where `True`, which is the opposite of SQL `CASE WHEN cond THEN replace`. If that reads backwards, use `mask`.",
        "`np.where(cond, a, b)` returns a plain array (no index), handy inside `assign`.",
    ],
)

# ============================================================== corr
corr = dict(
    slug="corr", file="51_corr", tier="less", title="DataFrame.corr", obj=pd.DataFrame.corr,
    url=DOC + "pandas.DataFrame.corr.html",
    what="Pairwise correlation between numeric columns: Pearson (linear), Spearman (rank) or Kendall (rank-pair).",
    ladder="Does confidence relate to correctness? Do judge scores track human scores (S11)? Is latency driven by tokens (S25 cost model)? Correlation is a quick first check before a proper test.",
    returns="A square correlation `DataFrame`.",
    params={
        "method": "`'pearson'` (default), `'spearman'`, `'kendall'`, or a callable `f(a, b) → float`",
        "min_periods": "minimum non-NaN pairs needed for a result (else NaN)",
        "numeric_only": "only use numeric columns (otherwise text columns raise)",
    },
    sections=[
        S("method — pearson, spearman, kendall", ["method"],
          py(LAB),
          py('''
llm = lab[lab["model"] == "llm"].assign(correct=lambda d: d["correct"].astype(int))
llm[["confidence", "correct", "latency_ms", "tokens"]].corr().round(2)
'''),
          md("`tokens` ↔ `latency_ms` is strongly positive: longer generations take longer, which is the basis of the S25 cost model. Rank methods are robust to outliers and only assume a monotonic relationship:"),
          py('llm[["confidence", "correct", "latency_ms", "tokens"]].corr(method="spearman").round(2)'),
          py('llm[["tokens", "latency_ms"]].corr(method="kendall").round(2)'),
          md("A callable defines your own measure, e.g. cosine similarity between two score vectors:"),
          py('''
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
llm[["confidence", "tokens"]].corr(method=cosine).round(3)
'''),
          ),
        S("numeric_only — text columns", ["numeric_only"],
          py('df.corr()'),
          py('df.corr(numeric_only=True).round(2).loc[["confidence"]]'),
          ),
        S("min_periods — too few pairs", ["min_periods"],
          md("Correlation on a handful of points is noise. `min_periods` returns NaN when there are too few non-missing pairs:"),
          py('''
small = llm[["confidence", "latency_ms"]].head(4)
small.corr().round(2).iloc[0, 1], small.corr(min_periods=5).iloc[0, 1]
'''),
          ),
        S("Series.corr — one pair", [],
          py('llm["tokens"].corr(llm["latency_ms"]).round(3)'),
          md("Correlation is not significance. With n = 16 llm rows, test it (e.g. `scipy.stats.pearsonr`) or bootstrap a CI (file 31) before you write the number in a README."),
          py('''
from scipy import stats
r, p = stats.pearsonr(llm.dropna(subset=["latency_ms"])["tokens"], llm.dropna(subset=["latency_ms"])["latency_ms"])
f"r = {r:.3f}, p = {p:.1e}"
'''),
          ),
    ],
    gotchas=[
        "Pearson measures **linear** association only; always look at a scatter plot too.",
        "Correlation with a 0/1 column (`correct`) is the point-biserial correlation. It's fine as a first look; AUROC is the better metric for \"does confidence separate right from wrong\".",
    ],
)

SPECS = [cut, qcut, melt, get_dummies, set_index, where, corr]
