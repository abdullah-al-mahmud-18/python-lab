import pandas as pd
from pandas.api.typing import DataFrameGroupBy
from h import S, md, py, norun

DOC = "https://pandas.pydata.org/docs/reference/api/"

LAB = 'lab = df[df["gold"].notna()].assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows'

# ============================================================== groupby
groupby = dict(
    slug="groupby", file="12_groupby", tier="daily", title="DataFrame.groupby", obj=pd.DataFrame.groupby,
    url=DOC + "pandas.DataFrame.groupby.html",
    what="Splits rows into groups by a key (column, function, array, index level) so you can compute something per group: split → apply → combine.",
    ladder="Every per-slice metric: accuracy per model, per language, per channel (S5 eval stats, S11 RAG eval, S17 agent reliability), cost per tenant (S20), and latency per backend (S25).",
    returns="A `DataFrameGroupBy` object. Nothing is computed until you call `.sum()`, `.mean()`, `.agg()`, `.transform()`, `.apply()`, `.size()` and so on.",
    intro="Most examples use `lab`, the labelled rows plus a boolean `correct` column. The mean of `correct` is accuracy.",
    params={
        "by": "column label(s), function, dict, Series/array, or `pd.Grouper`",
        "level": "group by MultiIndex level(s) (don't combine with `by`)",
        "as_index": "`True` keys become the index · `False` keys stay as columns (SQL-style)",
        "sort": "sort the group keys",
        "group_keys": "add group keys to the index of `.apply()` results",
        "observed": "Categorical keys: show only categories that occur (default `True` since 3.0)",
        "dropna": "`True` drops rows whose key is NaN · `False` makes NaN its own group",
    },
    sections=[
        S("by — what defines a group", ["by"],
          py(LAB),
          md("**A column label.** Accuracy per model:"),
          py('lab.groupby("model")["correct"].mean()'),
          md("**A list of labels**: one group per combination, so the result has a MultiIndex:"),
          py('lab.groupby(["model", "lang"])["correct"].agg(["mean", "size"])'),
          md("**A function**, called on each *index label*. Here the index is `ticket_id`, and the function buckets tickets into early and late IDs:"),
          py('lab.set_index("ticket_id").groupby(lambda tid: "T001-T015" if tid <= "T015" else "T016-T030")["correct"].mean()'),
          md("**A dict**, mapping index labels to groups. Only the listed labels are kept:"),
          py('lab.groupby({0: "first", 1: "first", 2: "second", 3: "second"})["correct"].size()'),
          md("**A Series or array** of the same length. It doesn't have to be a column of the frame, so you can group by something computed on the fly:"),
          py('''
conf_bucket = (lab["confidence"] >= 0.7).map({True: "conf>=0.7", False: "conf<0.7"}).rename("bucket")
lab.groupby(conf_bucket)["correct"].agg(["mean", "size"])
'''),
          md("That's the core of a confidence-threshold decision for the S3 cascade: low-confidence predictions are much less accurate."),
          md("**A `pd.Grouper`**, mostly for time. Here, tickets per day:"),
          py('''
t = df.assign(created_at=pd.to_datetime(df["created_at"]))
t.groupby(pd.Grouper(key="created_at", freq="D"))["ticket_id"].count().head(4)
'''),
          md("**A tuple is one key**, not several. Use a list for several keys."),
          ),
        S("level — group by index level", ["level"],
          py('''
m = lab.set_index(["model", "lang"])
m.groupby(level="lang")["correct"].mean()
'''),
          py('m.groupby(level=[0, 1])["correct"].size()'),
          py('m.groupby(by="model", level=0)'),
          ),
        S("as_index — keys in the index or as columns", ["as_index"],
          md("`as_index=False` gives SQL-style output, ready for `merge`, `to_csv` or `to_markdown`:"),
          py('lab.groupby("model", as_index=False)["correct"].mean()'),
          py('lab.groupby(["model", "lang"], as_index=False).agg(acc=("correct", "mean"), n=("correct", "size"))'),
          ),
        S("sort — order of the groups", ["sort"],
          py('df.groupby("channel")["ticket_id"].count()'),
          md("`sort=False` keeps the order of first appearance (email first, because T001 is an email):"),
          py('df.groupby("channel", sort=False)["ticket_id"].count()'),
          ),
        S("group_keys — keys in `apply` results", ["group_keys"],
          md("This only matters for `.apply()`. Example: the 2 least-confident predictions per model."),
          py('lab.groupby("model", group_keys=True)[["ticket_id", "confidence"]].apply(lambda g: g.nsmallest(2, "confidence"))'),
          py('lab.groupby("model", group_keys=False)[["ticket_id", "confidence"]].apply(lambda g: g.nsmallest(2, "confidence"))'),
          ),
        S("observed — unused categories", ["observed"],
          md("With a Categorical key, a category can exist with no rows, like a label you haven't seen yet. `observed=False` lists it anyway; that's useful for per-class reports that must show every class:"),
          py('''
c = lab.assign(gold=pd.Categorical(lab["gold"], categories=["account", "billing", "delivery", "technical", "returns"]))
c.groupby("gold")["correct"].agg(["mean", "size"])
'''),
          py('c.groupby("gold", observed=False)["correct"].agg(["mean", "size"])'),
          ),
        S("dropna — missing keys", ["dropna"],
          md("`gold` has 2 NaN values. By default those rows silently disappear from grouped results:"),
          py('df.groupby("gold")["ticket_id"].count()'),
          py('df.groupby("gold", dropna=False)["ticket_id"].count()'),
          md("30 vs 32 rows: if you divide by `len(df)` later, the totals won't add up. Decide explicitly."),
          ),
        S("What you can call on a GroupBy", [],
          py('''
g = lab.groupby("model")
print(g.size())                            # rows per group
print(g.ngroups, list(g.groups))           # number + names of groups
print(g.get_group("tfidf")[["ticket_id", "correct"]].head(2))
'''),
          md("`size()` counts rows; `count()` counts **non-null** values per column, so they differ when there's missing data:"),
          py('df.groupby("model")[["latency_ms", "gold"]].count()'),
          md("Iterating gives `(key, sub-frame)` pairs. It's fine for printing, but slow for computing; prefer `agg`/`transform`:"),
          py('''
for model, sub in lab.groupby("model"):
    print(model, len(sub), round(sub["correct"].mean(), 3))
'''),
          ),
    ],
    gotchas=[
        "`df.groupby('k').mean()` fails if there are text columns. Select the numeric columns first: `df.groupby('k')[['a', 'b']].mean()`.",
        "Grouped `apply` in pandas 3 excludes the grouping columns from what your function sees.",
        "For many aggregations with nice names, use named aggregation: `.agg(acc=('correct', 'mean'))` (file 13).",
    ],
)

# ============================================================== groupby agg
agg = dict(
    slug="agg", file="13_groupby_agg", tier="daily", title="DataFrameGroupBy.agg", obj=DataFrameGroupBy.agg,
    url=DOC + "pandas.api.typing.DataFrameGroupBy.agg.html",
    what="Computes one or more summary values per group (and per column). `aggregate` is the same method under a longer name.",
    ladder="The per-slice eval table: accuracy, n, mean confidence, p95 latency and cost per model or language (S5, S11, S17, S20, S25). It becomes the README table behind every \"number\" a stage exits with.",
    returns="A `DataFrame` with one row per group (MultiIndex columns if you ask for several functions per column).",
    params={
        "func": "function, string name, list of them, dict `{col: func(s)}`, or `None` for named aggregation",
        "*args": "positional arguments passed to `func`",
        "engine": "`'cython'` (default) or `'numba'` (JIT-compiled user functions)",
        "engine_kwargs": "numba options: `{'nogil': …, 'parallel': …}`",
        "**kwargs": "named aggregation `out_name=(column, func)`, or keyword arguments for `func`",
    },
    sections=[
        S("func — one function", ["func"],
          py(LAB),
          py('lab.groupby("model")[["confidence", "latency_ms"]].agg("mean").round(2)'),
          md("A NumPy function or your own function works too. It receives each group's column as a Series and must return **one** value:"),
          py('lab.groupby("model")["latency_ms"].agg(lambda s: s.quantile(0.95))'),
          ),
        S("func — a list: several stats per column", ["func"],
          py('lab.groupby("model")["correct"].agg(["mean", "sum", "size"])'),
          md("On several columns you get MultiIndex columns `(column, function)`:"),
          py('lab.groupby("model")[["confidence", "tokens"]].agg(["mean", "max"]).round(2)'),
          ),
        S("func — a dict: different stats per column", ["func"],
          py('lab.groupby("model").agg({"correct": "mean", "latency_ms": ["median", "max"], "cost_usd": "sum"}).round(4)'),
          ),
        S("**kwargs — named aggregation (the one to remember)", ["**kwargs"],
          md("`func=None` plus keyword arguments in the form `new_name=(column, function)` gives flat, readable column names. This is the form to use for eval tables:"),
          py('''
report = lab.groupby("model").agg(
    n=("correct", "size"),
    accuracy=("correct", "mean"),
    mean_conf=("confidence", "mean"),
    p95_latency_ms=("latency_ms", lambda s: s.quantile(0.95)),
    cost_usd=("cost_usd", "sum"),
).round(3)
report
'''),
          md("`pd.NamedAgg(column=..., aggfunc=...)` is the same thing, more verbose:"),
          py('lab.groupby("lang").agg(acc=pd.NamedAgg(column="correct", aggfunc="mean"))'),
          md("When `func` is a callable, extra keyword arguments are passed on to it:"),
          py('''
def share_above(s, cut):
    return (s > cut).mean()
lab.groupby("model")["confidence"].agg(share_above, cut=0.8)
'''),
          ),
        S("*args — positional arguments for func", ["*args"],
          py('lab.groupby("model")["confidence"].agg(share_above, 0.9)'),
          ),
        S("engine / engine_kwargs — numba JIT", ["engine", "engine_kwargs"],
          md("For a **custom** function on millions of rows, `engine='numba'` compiles it. The function must accept `(values, index)` as NumPy arrays, and the first call is slow because it compiles. On 30 rows it isn't worth it; this just shows the mechanics:"),
          py('''
import numpy as np
def spread(values, index):
    return values.max() - values.min()
lab.groupby("model")[["confidence"]].agg(spread, engine="numba", engine_kwargs={"nogil": True, "parallel": False})
'''),
          md("A normal Python function with `engine='numba'` fails, because the signature must be `(values, index)`:"),
          py('lab.groupby("model")[["confidence"]].agg(lambda s: s.max() - s.min(), engine="numba")'),
          ),
        S("Related shortcuts", [],
          md("Common stats have their own methods, which are shorter and fast:"),
          py('lab.groupby("model")["correct"].mean()'),
          py('lab.groupby("model")["confidence"].describe().round(2)'),
          md("`agg` keeps one row per group. To put a group statistic back on **every row**, use `transform` (file 34)."),
          ),
    ],
    gotchas=[
        "A function passed to `agg` must reduce a group to a single value; returning a Series raises an error or gives strange output.",
        "Lambdas in a list all get the column name `<lambda>`. Use named aggregation to name them.",
        "`size` counts rows (NaN included); `count` counts non-null values.",
    ],
)

# ============================================================== merge
merge = dict(
    slug="merge", file="14_merge", tier="daily", title="DataFrame.merge", obj=pd.DataFrame.merge,
    url=DOC + "pandas.DataFrame.merge.html",
    what="Joins two DataFrames on key columns or indexes, like SQL `JOIN`.",
    ladder="Joining predictions with gold labels (S1/S5), judge scores with answers (S11), run results with config tables, and cost data with tenant lookups (S20).",
    returns="A new `DataFrame`.",
    intro="""
Examples join `df` (tickets) with `teams` (a 4-row lookup: label → team, SLA). Note the mismatch on purpose: `teams` has **no** `technical` row but has an extra `returns` row.
""",
    params={
        "right": "the other DataFrame (or a named Series)",
        "how": "`'inner'`, `'left'`, `'right'`, `'outer'`, `'cross'`, `'left_anti'`, `'right_anti'`",
        "on": "key column(s) present in both frames",
        "left_on": "key column(s) in the left frame (when names differ)",
        "right_on": "key column(s) in the right frame",
        "left_index": "use the left frame's index as the key",
        "right_index": "use the right frame's index as the key",
        "sort": "sort the result by the keys",
        "suffixes": "added to overlapping non-key column names",
        "copy": "**deprecated** — no effect under Copy-on-Write",
        "indicator": "add a `_merge` column: `left_only` / `right_only` / `both`",
        "validate": "check key uniqueness: `'1:1'`, `'1:m'`, `'m:1'`, `'m:m'`",
    },
    sections=[
        S("right / left_on / right_on — what to join on", ["right", "left_on", "right_on"],
          py("teams"),
          md("The key names differ (`pred` vs `label`), so use `left_on`/`right_on`. Both key columns are kept:"),
          py('df.merge(teams, left_on="pred", right_on="label")[["ticket_id", "pred", "label", "team", "sla_hours"]].head(4)'),
          ),
        S("on — same key name on both sides", ["on"],
          py('''
routed = df[["ticket_id", "pred"]].rename(columns={"pred": "label"})
routed.merge(teams, on="label").head(3)
'''),
          md("Without `on`, pandas joins on **all** columns with the same name. That's convenient, but it's a classic silent bug when an extra shared column (`created_at`, `id`) sneaks in."),
          ),
        S("how — which rows survive", ["how"],
          py('''
r = routed.drop_duplicates()
for h in ["inner", "left", "right", "outer"]:
    out = r.merge(teams, on="label", how=h)
    print(f"{h:6} rows={len(out):2}  labels={sorted(out['label'].unique())}")
'''),
          md("`left` keeps every ticket. `technical` tickets get NaN for team, which is exactly the routing gap you want to find:"),
          py('r.merge(teams, on="label", how="left").query("team.isna()")'),
          md("`right` / `outer` also keep `returns`, a team with no tickets:"),
          py('r.merge(teams, on="label", how="outer").tail(2)'),
          md("**New in pandas 3.0:** `left_anti` returns only left rows with **no** match, which answers \"which tickets have no team?\" directly. `right_anti` is the mirror:"),
          py('r.merge(teams, on="label", how="left_anti")'),
          py('r.merge(teams, on="label", how="right_anti")'),
          md("`cross` is the Cartesian product, every pair. It's useful for building an experiment grid (models × prompts):"),
          py('''
models = pd.DataFrame({"model": ["tfidf", "llm"]})
prompts = pd.DataFrame({"prompt": ["zero-shot", "5-shot", "5-shot+CoT"]})
models.merge(prompts, how="cross")
'''),
          ),
        S("indicator — where did each row come from", ["indicator"],
          py('r.merge(teams, on="label", how="outer", indicator=True)["_merge"].value_counts()'),
          md("Pass a string to name the column:"),
          py('r.merge(teams, on="label", how="outer", indicator="source").drop_duplicates("label")[["label", "team", "source"]]'),
          ),
        S("validate — catch duplicate keys", ["validate"],
          md("Joining predictions to gold labels should be 1:1. `df` has duplicate `ticket_id`s (T007 twice, T015 twice), and `validate` catches that before it silently multiplies rows:"),
          py('''
gold = df[["ticket_id", "gold"]].drop_duplicates()
preds = df[["ticket_id", "pred", "model"]]
preds.merge(gold, on="ticket_id", validate="1:1")
'''),
          py('len(preds.merge(gold, on="ticket_id", validate="m:1"))'),
          md("Without deduplication the row count grows: each of the two T007 rows matches two gold rows, giving 4:"),
          py('len(df.merge(df[["ticket_id", "gold"]], on="ticket_id"))'),
          ),
        S("suffixes — overlapping column names", ["suffixes"],
          md("Compare two models on the same tickets. Both frames have a `pred` column:"),
          py('''
a = df[df["model"] == "tfidf"][["ticket_id", "pred"]]
b = df[df["model"] == "llm"][["ticket_id", "pred"]]
pd.merge(a, b, on="ticket_id", how="outer").head(3)
'''),
          py('pd.merge(a, b, on="ticket_id", how="outer", suffixes=("_tfidf", "_llm")).query("pred_tfidf == pred_tfidf and pred_llm == pred_llm")'),
          md("Only T015 was scored by both models, so it's the only row with two predictions."),
          ),
        S("left_index / right_index — join on the index", ["left_index", "right_index"],
          py('''
team_by_label = teams.set_index("label")
r.merge(team_by_label, left_on="label", right_index=True).head(3)
'''),
          py('''
acc = df[df.gold.notna()].assign(c=lambda d: d.gold == d.pred).groupby("pred")["c"].mean().rename("acc")
team_by_label.merge(acc, left_index=True, right_index=True)
'''),
          ),
        S("sort — order of the result", ["sort"],
          py('r.merge(teams, on="label", how="left", sort=True)[["ticket_id", "label"]].head(4)'),
          ),
        S("copy — deprecated", ["copy"],
          md("Under Copy-on-Write (pandas 3) `copy` does nothing and is deprecated:"),
          py('len(r.merge(teams, on="label", copy=False))'),
          ),
    ],
    gotchas=[
        "Always check `len()` before and after a merge. An unexpected increase means duplicate keys; use `validate=`.",
        "Key dtypes must match: `'5'` (str) does not match `5` (int). Cast first.",
        "`df.join(other)` is a shortcut for index-based merges; `merge` covers everything.",
    ],
)

# ============================================================== assign
assign = dict(
    slug="assign", file="15_assign", tier="daily", title="DataFrame.assign", obj=pd.DataFrame.assign,
    url=DOC + "pandas.DataFrame.assign.html",
    what="Returns a **new** DataFrame with columns added or replaced. The original is untouched.",
    ladder="Adding `correct`, `needs_review`, `cost_per_1k` and similar derived columns inside readable method chains (S1, S5, S20).",
    returns="A new `DataFrame` (the original is unchanged).",
    params={"**kwargs": "`new_col=value`, where the value is a scalar, array/Series, or a function of the DataFrame"},
    sections=[
        S("**kwargs — values", ["**kwargs"],
          md("A scalar is broadcast to every row; a Series is aligned on the index:"),
          py('''
out = df.assign(run_id="run-42", conf_pct=df["confidence"] * 100)
out[["ticket_id", "run_id", "conf_pct"]].head(3)
'''),
          py('"run_id" in df.columns     # df itself did not change'),
          ),
        S("**kwargs — callables (the useful form)", ["**kwargs"],
          md("A function receives the DataFrame **as it is at that point in the chain**. That's what makes `assign` work after filters, where `df[...]` would refer to the wrong frame:"),
          py('''
(df[df["gold"].notna()]
   .assign(correct=lambda d: d["gold"] == d["pred"])
   .groupby("model")["correct"].mean())
'''),
          ),
        S("**kwargs — later columns can use earlier ones", ["**kwargs"],
          md("Keywords are evaluated in order, so a later callable can use a column created earlier in the same call:"),
          py('''
df.assign(
    cost_per_1k_tickets=lambda d: d["cost_usd"] * 1000,
    expensive=lambda d: d["cost_per_1k_tickets"] > 0.5,
)[["ticket_id", "model", "cost_per_1k_tickets", "expensive"]].head(4)
'''),
          ),
        S("**kwargs — replacing a column", ["**kwargs"],
          py('df.assign(created_at=lambda d: pd.to_datetime(d["created_at"]))["created_at"].dtype'),
          md("Column names must be valid Python identifiers. For names with spaces, unpack a dict:"),
          py('df.assign(**{"latency (s)": df["latency_ms"] / 1000})[["ticket_id", "latency (s)"]].head(2)'),
          ),
    ],
    gotchas=[
        "`assign` vs `df['col'] = …`: `assign` returns a new frame (good for chains); bracket assignment changes `df` itself.",
        "A non-callable value refers to the *original* frame. After a filter, use a lambda, or the Series aligns on the index and gives NaN or the wrong rows.",
    ],
)

# ============================================================== map
map_ = dict(
    slug="map", file="16_series_map", tier="daily", title="Series.map", obj=pd.Series.map,
    url=DOC + "pandas.Series.map.html",
    what="Transforms each value of a Series using a dict, another Series, or a function: element by element.",
    ladder="Label normalization and remapping (`'bill' → 'billing'`), mapping labels to IDs for training (S22, S23), and Banglish spelling normalization tables (S37).",
    returns="A `Series` of the same length and index.",
    params={
        "func": "dict, Series (lookup), or a function applied to each value",
        "na_action": "`'ignore'` = don't call the function on NaN, keep NaN",
        "engine": "JIT decorator for `func` (needs a library supporting pandas' executor API; numba 0.68 is rejected)",
        "**kwargs": "extra keyword arguments passed to the function",
    },
    sections=[
        S("func — a dict (lookup table)", ["func"],
          md("Values missing from the dict become **NaN**, so check for them:"),
          py('''
label2id = {"account": 0, "billing": 1, "delivery": 2, "technical": 3}
df["gold"].map(label2id).head(5)
'''),
          py('df["pred"].map({"billing": "Finance", "delivery": "Logistics"}).value_counts(dropna=False)'),
          md("To keep unmapped values instead of NaN, use `Series.replace` or `.map(d).fillna(original)`:"),
          py('df["pred"].replace({"billing": "Finance"}).unique()'),
          ),
        S("func — a Series (lookup by index)", ["func"],
          md("A Series works like a dict: its index is the key. Here the lookup comes from the `teams` table:"),
          py('''
sla = teams.set_index("label")["sla_hours"]
df.assign(sla=df["pred"].map(sla))[["ticket_id", "pred", "sla"]].head(5)
'''),
          ),
        S("func — a function", ["func"],
          py('df["text"].map(len).head(3)'),
          py('df["text"].map(lambda t: t.lower().split()[0]).head(3)'),
          md("For string work, `.str` methods (`df['text'].str.len()`) are usually faster and handle NaN for you."),
          ),
        S("na_action — skip NaN", ["na_action"],
          md("Without it, your function receives NaN and may crash:"),
          py('df["gold"].map(lambda s: s.upper()).head(3)'),
          py('df["gold"].map(lambda s: s.upper(), na_action="ignore").iloc[[0, 26, 31]]'),
          ),
        S("**kwargs — extra arguments for the function", ["**kwargs"],
          py('''
def bucket(conf, cut):
    return "high" if conf >= cut else "low"
df["confidence"].map(bucket, cut=0.75).value_counts()
'''),
          ),
        S("engine — JIT-compile the function", ["engine"],
          md("""`engine` is new in pandas 3.x. You pass a JIT **decorator** (the docs name `numba.jit`/`numba.njit`, `bodo.jit`, `blosc2.jit`), and pandas hands your function to that library to compile. It works only if the library implements pandas' new executor interface. With **numba 0.68.1** (installed here) pandas rejects the decorator:"""),
          py('''
import numba
df["latency_ms"].fillna(0).map(lambda x: x / 1000.0, engine=numba.njit).head(3)
'''),
          md("So for now, leave `engine` unset. For speed, use vectorized arithmetic instead, which is faster than any per-element function: `df['latency_ms'] / 1000`. It also never works with a dict or Series mapping:"),
          py('df["pred"].map({"billing": 1}, engine=numba.njit)'),
          ),
    ],
    gotchas=[
        "A dict lookup turns unknown keys into NaN silently. After mapping labels to IDs, assert `ids.notna().all()`.",
        "`Series.map` is element-wise. `DataFrame.map` (formerly `applymap`) is the element-wise version for whole frames.",
    ],
)

# ============================================================== apply
apply = dict(
    slug="apply", file="17_apply", tier="daily", title="DataFrame.apply", obj=pd.DataFrame.apply,
    url=DOC + "pandas.DataFrame.apply.html",
    what="Calls a function on each **column** (`axis=0`) or each **row** (`axis=1`) and combines the results.",
    ladder="Row-wise logic that needs several columns: build a prompt from text + metadata (S3), score an answer against its reference (S11), decide routing from confidence + language (S26).",
    returns="A `Series` or `DataFrame`, depending on what the function returns and on `result_type`.",
    intro="`apply` is flexible but slow, because it's a Python loop. Prefer vectorized operations (`df['a'] * df['b']`, `.str`, `np.where`) when you can, and keep `apply` for logic that really needs a Python function.",
    params={
        "func": "function (or list/dict of functions) applied to each column or row",
        "axis": "`0`/`'index'` = function gets each column · `1`/`'columns'` = each row",
        "raw": "pass NumPy arrays instead of Series (faster, no labels)",
        "result_type": "`axis=1` only: `'expand'`, `'reduce'`, `'broadcast'`, or `None`",
        "args": "tuple of positional arguments for `func`",
        "by_row": "list/dict funcs: `'compat'` tries element-wise first · `False` passes whole Series",
        "engine": "`'numba'` (with `raw=True`; string form being phased out) or a JIT decorator (numba 0.68 rejected)",
        "engine_kwargs": "options for the numba engine",
        "**kwargs": "keyword arguments for `func`",
    },
    sections=[
        S("func / axis=0 — one call per column", ["func", "axis"],
          py('df[["confidence", "latency_ms", "tokens"]].apply(lambda col: col.max() - col.min())'),
          ),
        S("axis=1 — one call per row", ["axis"],
          md("The function receives each row as a Series and can read any column by name. Example: build the LLM prompt for each ticket:"),
          py('''
def make_prompt(row):
    return f"[{row['lang']}/{row['channel']}] Classify: {row['text']}"
df.apply(make_prompt, axis=1).head(3)
'''),
          md("A routing rule that needs two columns:"),
          py('''
def route(row):
    if row["confidence"] >= 0.8:
        return "auto"
    return "human" if row["lang"] == "banglish" else "llm-retry"
df.assign(route=df.apply(route, axis=1))["route"].value_counts()
'''),
          md("The vectorized version is equivalent and much faster on big frames:"),
          py('''
import numpy as np
v = np.where(df["confidence"] >= 0.8, "auto", np.where(df["lang"] == "banglish", "human", "llm-retry"))
(v == df.apply(route, axis=1)).all()
'''),
          ),
        S("result_type — shape of row-wise results", ["result_type"],
          md("If the function returns a list or tuple per row, by default you get a Series of lists. `'expand'` turns them into columns:"),
          py('df.head(3).apply(lambda r: (r["gold"], r["pred"]), axis=1)'),
          py('df.head(3).apply(lambda r: (r["gold"], r["pred"]), axis=1, result_type="expand")'),
          md("Returning a **Series** names the new columns. That's the cleanest way to compute several values per row:"),
          py('df.head(3).apply(lambda r: pd.Series({"n_words": len(r["text"].split()), "is_err": r["gold"] != r["pred"]}), axis=1)'),
          md("`'broadcast'` keeps the original shape and columns, filling them with the function's result:"),
          py('df[["confidence", "cost_usd"]].head(3).apply(lambda r: r.max(), axis=1, result_type="broadcast")'),
          md("`'reduce'` forces a Series even when the function returns lists:"),
          py('df.head(2).apply(lambda r: [r["gold"], r["pred"]], axis=1, result_type="reduce")'),
          ),
        S("raw — NumPy arrays instead of Series", ["raw"],
          md("With `raw=True` the function gets a plain `ndarray`, with no labels and no per-call Series construction, so it's faster. Use it only for numeric logic that doesn't need column names:"),
          py('df[["confidence", "latency_ms"]].apply(lambda a: type(a).__name__, raw=True)'),
          py('df[["confidence", "tokens"]].apply(lambda a: a.mean(), raw=True)'),
          ),
        S("args / **kwargs — extra arguments", ["args", "**kwargs"],
          py('''
def above(col, cut, scale=1.0):
    return (col * scale > cut).mean()
df[["confidence"]].apply(above, args=(0.8,))
'''),
          py('df[["confidence"]].apply(above, args=(80,), scale=100)'),
          ),
        S("by_row — lists/dicts of functions", ["by_row"],
          md("This only matters when `func` is a list or dict of *callables*. With `'compat'` (default), pandas first tries to apply each function element by element; `False` hands each function the whole column:"),
          py('df[["confidence"]].head(3).apply([lambda x: x * 100], by_row="compat")'),
          py('df[["confidence"]].head(3).apply([lambda s: s / s.max()], by_row=False)'),
          ),
        S("engine / engine_kwargs — numba", ["engine", "engine_kwargs"],
          md("""Two ways are documented:
- the string `engine="numba"` with `raw=True`. It works today, but the docs warn that string values will stop being supported in a future version;
- a decorator such as `numba.jit`. This is the new style, and it needs the JIT library to support pandas' executor interface. **numba 0.68.1 doesn't yet**, so pandas rejects it.

It's worth it only on large numeric frames, and the first call includes compile time."""),
          py('df[["confidence", "tokens"]].apply(lambda a: a.max() - a.min(), raw=True, engine="numba", engine_kwargs={"nogil": True})'),
          py('''
import numba
df[["confidence", "tokens"]].apply(lambda a: a.max() - a.min(), raw=True, engine=numba.jit)
'''),
          ),
    ],
    gotchas=[
        "`df.apply(f, axis=1)` on 1M rows takes seconds to minutes. Look for a vectorized form first.",
        "For grouped work use `groupby(...).agg/transform/apply`, not `apply` with manual filtering inside.",
    ],
)

# ============================================================== isin
isin = dict(
    slug="isin", file="18_isin", tier="daily", title="Series.isin", obj=pd.Series.isin,
    url=DOC + "pandas.Series.isin.html",
    what="Returns a boolean Series: `True` where each value is in the given set of values. It's the pandas version of SQL `IN (…)`.",
    ladder="Filtering to a slice (\"only billing and delivery\"), keeping tickets that are in the golden set, excluding contaminated IDs (S32).",
    returns="A boolean `Series` with the same index.",
    params={"values": "list, set, tuple, Series, Index or array of allowed values"},
    sections=[
        S("values — the allowed set", ["values"],
          py('df[df["pred"].isin(["billing", "delivery"])]["pred"].value_counts()'),
          md("Negate with `~`: everything **not** in the set:"),
          py('df[~df["channel"].isin({"email", "chat"})]["channel"].unique()'),
          md("Another column as the set: tickets whose ID is in a reviewed list (e.g. a golden-set file):"),
          py('''
reviewed = pd.Series(["T001", "T006", "T011", "T999"])
df[df["ticket_id"].isin(reviewed)][["ticket_id", "gold"]]
'''),
          md("Set difference: which reviewed IDs are **not** in the data at all?"),
          py('reviewed[~reviewed.isin(df["ticket_id"])]'),
          ),
        S("NaN and types", [],
          md("`isin` matches NaN if NaN is in the values:"),
          py('df["gold"].isin([np.nan]).sum()'),
          md("Types must match: the string `'5'` does not match the integer `5`:"),
          py('pd.Series([5, 6]).isin(["5"]).tolist(), pd.Series([5, 6]).isin([5]).tolist()'),
          ),
        S("DataFrame.isin — per column", [],
          md("On a DataFrame, a dict checks each column against its own set:"),
          py('df[["lang", "model"]].isin({"lang": ["banglish"], "model": ["llm"]}).all(axis=1).sum()'),
          ),
    ],
    gotchas=["Passing a single string checks membership character by character in some contexts and raises in others, so always pass a list: `isin(['billing'])`."],
)

SPECS = [groupby, agg, merge, assign, map_, apply, isin]
