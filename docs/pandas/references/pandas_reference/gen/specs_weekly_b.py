import pandas as pd
from h import S, md, py, norun

DOC = "https://pandas.pydata.org/docs/reference/api/"

# ============================================================== concat
concat = dict(
    slug="concat", file="26_concat", tier="weekly", title="pandas.concat", obj=pd.concat,
    url=DOC + "pandas.concat.html",
    what="Stacks DataFrames/Series on top of each other (rows) or side by side (columns).",
    ladder="Combining result files from several runs or models into one table (S5, S14 ablations, S25 benchmarks), and building a dataset from several sources (S32).",
    returns="A `DataFrame` or `Series`.",
    intro="Examples split `df` into pieces (per model, per run) and put them back together, as you would with per-run result files.",
    params={
        "objs": "list (or dict) of DataFrames/Series to combine",
        "axis": "`0` stack rows (default) · `1` side by side (align on index)",
        "join": "`'outer'` keep all columns (default) · `'inner'` only shared columns",
        "ignore_index": "renumber the result 0…n−1",
        "keys": "add an outer index level naming each piece",
        "levels": "explicit values (and order) for the `keys` level",
        "names": "names for the levels created by `keys`",
        "verify_integrity": "raise if the result index has duplicates",
        "sort": "sort the non-concatenation axis when it isn't aligned (`join='outer'`)",
        "copy": "**deprecated** — no effect under Copy-on-Write",
        "union_categories": "**new in 3.1**: combine differing Categorical categories instead of falling back to object/str",
    },
    sections=[
        S("objs / axis=0 — stack rows", ["objs", "axis"],
          py('''
tfidf = df[df["model"] == "tfidf"][["ticket_id", "pred", "confidence"]]
llm = df[df["model"] == "llm"][["ticket_id", "pred", "confidence"]]
both = pd.concat([tfidf, llm])
len(tfidf), len(llm), len(both)
'''),
          md("The original row labels are kept, so they can repeat when the pieces came from different files:"),
          py('pd.concat([tfidf.head(2), tfidf.head(2)]).index.tolist()'),
          ),
        S("ignore_index — fresh 0…n−1 index", ["ignore_index"],
          py('pd.concat([tfidf.head(2), llm.head(2)], ignore_index=True)'),
          ),
        S("keys / names — remember where each piece came from", ["keys", "names"],
          md("With `keys`, the piece name becomes an outer index level. That's how you label run results:"),
          py('''
runs = pd.concat([tfidf.head(2), llm.head(2)], keys=["run-tfidf", "run-llm"], names=["run", "row"])
runs
'''),
          py('runs.reset_index(level="run").head(3)'),
          md("A dict does the same thing, with the dict keys as the keys:"),
          py('pd.concat({"tfidf": tfidf.head(1), "llm": llm.head(1)}).index.tolist()'),
          ),
        S("levels — fix the order of the keys level", ["levels"],
          md("Rare: give the full set (and order) of values for the `keys` level, including values that don't appear yet:"),
          py('''
r = pd.concat([tfidf.head(1), llm.head(1)], keys=["tfidf", "llm"], levels=[["llm", "tfidf", "bert"]])
r.index.levels[0].tolist()
'''),
          ),
        S("join — what happens to columns that differ", ["join"],
          md("New runs often log extra columns. `outer` (default) keeps all of them and fills the gaps with NaN; `inner` keeps only the shared ones:"),
          py('''
v1 = df[["ticket_id", "pred"]].head(2)
v2 = df[["ticket_id", "pred", "latency_ms"]].iloc[2:4]
print(pd.concat([v1, v2]))
print(pd.concat([v1, v2], join="inner"))
'''),
          ),
        S("axis=1 — side by side", ["axis"],
          md("Columns are aligned on the **index**, so rows with labels missing on one side get NaN. Here we line up per-model accuracy and mean confidence:"),
          py('''
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d.gold == d.pred)
acc = lab.groupby("model")["correct"].mean().rename("accuracy")
conf = lab.groupby("model")["confidence"].mean().rename("mean_conf")
pd.concat([acc, conf], axis=1).round(3)
'''),
          ),
        S("sort — column order when columns differ", ["sort"],
          py('''
a = pd.DataFrame({"pred": ["billing"], "ticket_id": ["T001"]})
b = pd.DataFrame({"ticket_id": ["T002"], "model": ["llm"]})
print(pd.concat([a, b]).columns.tolist())
print(pd.concat([a, b], sort=True).columns.tolist())
'''),
          ),
        S("verify_integrity — refuse duplicate labels", ["verify_integrity"],
          md("Useful when the index is meant to be a key (e.g. `ticket_id`), so that the same ticket can't sneak in twice from two files:"),
          py('''
a = df.drop_duplicates().set_index("ticket_id").loc[["T001", "T002"], ["pred"]]
b = df.drop_duplicates().set_index("ticket_id").loc[["T002", "T003"], ["pred"]]
pd.concat([a, b], verify_integrity=True)
'''),
          ),
        S("union_categories — Categorical columns with different categories", ["union_categories"],
          md("Two files from different runs where `pred` is categorical, each with its own categories. By default the categories don't match, so the result isn't categorical any more. `union_categories=True` (new in 3.1) keeps a categorical with the union of the categories:"),
          py('''
c1 = pd.DataFrame({"pred": pd.Categorical(["billing", "account"])})
c2 = pd.DataFrame({"pred": pd.Categorical(["delivery", "billing"])})
print(pd.concat([c1, c2])["pred"].dtype)
r = pd.concat([c1, c2], union_categories=True)["pred"]
print(r.dtype, list(r.cat.categories))
'''),
          ),
        S("copy — deprecated", ["copy"],
          py('len(pd.concat([tfidf, llm], copy=False))'),
          ),
        S("Pattern: one table from many result files", [],
          md("This is the most common real use: read every run's file and stack them, tagging each one by its filename:"),
          py('''
from pathlib import Path
Path("runs").mkdir(exist_ok=True)
for m, part in df.groupby("model"):
    part.to_csv(f"runs/{m}.csv", index=False)

files = sorted(Path("runs").glob("*.csv"))
allruns = pd.concat({f.stem: pd.read_csv(f) for f in files}, names=["run", None]).reset_index(level="run")
allruns.groupby("run").size()
'''),
          ),
    ],
    gotchas=[
        "Don't concat inside a loop (`res = pd.concat([res, new])`), which copies everything each time. Collect the pieces in a list and concat once.",
        "Different dtypes for the same column across pieces (int in one, str in another) give an `object` column. Check `dtypes` after combining.",
    ],
)

# ============================================================== str.contains
str_contains = dict(
    slug="str_contains", file="27_str_contains", tier="weekly", title="Series.str.contains", obj=pd.Series.str.contains,
    url=DOC + "pandas.Series.str.contains.html",
    what="For each string, tells whether it contains a pattern (a regex by default, or a plain substring).",
    ladder="Keyword slices in error analysis (\"all tickets mentioning refund\"), finding error codes like `ERR_4031` that dense retrieval misses (S18), and simple heuristic filters on corpora (S32).",
    returns="A boolean `Series` (missing values follow `na`).",
    params={
        "pat": "pattern: regex (default) or literal string (with `regex=False`)",
        "case": "case-sensitive match (`True` default)",
        "flags": "`re` flags, e.g. `re.IGNORECASE`",
        "na": "value to return for missing strings",
        "regex": "`True` treat `pat` as regex · `False` plain substring",
    },
    sections=[
        S("pat — substring or regex", ["pat"],
          py('df[df["text"].str.contains("order")]["text"].tolist()'),
          md("Matching is **case-sensitive** by default. `\"refund\"` finds nothing, because both refund tickets start with a capital R. See `case` below:"),
          py('df["text"].str.contains("refund").sum()'),
          md("A regex finds several keywords (and spellings) at once, here English and Banglish \"refund\", or a structure such as an error code:"),
          py('df[df["text"].str.contains(r"[Rr]efund|taka ferot")]["ticket_id"].tolist()'),
          py('df[df["text"].str.contains(r"\\b[A-Z]{3}_\\d{4}\\b")][["ticket_id", "text"]]'),
          md("Word boundaries (`\\b`) stop a short keyword matching inside longer words. `\"app\"` also hits \"*app*lied\" (T018); `\\bapp\\b` doesn't:"),
          py('df[df["text"].str.contains("app")]["ticket_id"].tolist(), df[df["text"].str.contains(r"\\bapp\\b")]["ticket_id"].tolist()'),
          ),
        S("case / flags — case sensitivity", ["case", "flags"],
          py('df["text"].str.contains("refund").sum(), df["text"].str.contains("refund", case=False).sum()'),
          md("`flags` takes the `re` module flags, which gives the same result through regex options:"),
          py('''
import re
df["text"].str.contains("refund", flags=re.IGNORECASE).sum()
'''),
          ),
        S("regex — literal matching", ["regex"],
          md("Characters such as `?`, `.`, `(` and `+` are special in regex. `regex=False` matches them literally, which is also faster:"),
          py('df["text"].str.contains("??", regex=False).sum()'),
          py('df["text"].str.contains("??")'),
          md("For user-provided search terms, either set `regex=False` or escape them with `re.escape(term)`."),
          ),
        S("na — missing values", ["na"],
          md("`tags` has 4 missing values. With the pandas 3 `str` dtype, missing values give `False` by default, so the result is a clean boolean mask:"),
          py('df["tags"].str.contains("urgent").iloc[[8, 9, 12]].tolist()'),
          md("`na=` sets what missing values return. With `na=True` they count as matches, which is useful if \"unknown\" should be reviewed:"),
          py('df["tags"].str.contains("urgent", na=True).sum(), df["tags"].str.contains("urgent").sum()'),
          md("On an `object` column (common when data comes from Python lists or JSON), missing values give `NaN`, and the mask can't be used to filter until you set `na=False`:"),
          py('''
o = df["tags"].astype(object)
print(o.str.contains("urgent").iloc[[8, 9]].tolist())
o[o.str.contains("urgent")]
'''),
          py('len(o[o.str.contains("urgent", na=False)])'),
          ),
    ],
    gotchas=[
        "`.str` methods only work on string-like Series; numbers raise `AttributeError: Can only use .str accessor with string values`.",
        "Related: `str.startswith`, `str.endswith`, `str.match` (anchored at the start), `str.fullmatch`.",
    ],
)

# ============================================================== str.replace
str_replace = dict(
    slug="str_replace", file="28_str_replace", tier="weekly", title="Series.str.replace", obj=pd.Series.str.replace,
    url=DOC + "pandas.Series.str.replace.html",
    what="Replaces a substring or regex match in every string of a Series.",
    ladder="Text normalization before TF-IDF or embeddings (S1, S7), masking PII such as phone numbers and order IDs (S12, S33 baseline), and Banglish spelling normalization (S37).",
    returns="A `Series` of strings.",
    intro="In pandas 2+, `regex=False` is the **default**: `pat` is a plain string unless you say otherwise.",
    params={
        "pat": "string, compiled regex, or a dict `{pattern: replacement}`",
        "repl": "replacement string, or a function of the match object (regex only)",
        "n": "max replacements per string (`-1` = all)",
        "case": "`False` = ignore case (`None` = default, case-sensitive)",
        "flags": "`re` flags (regex only)",
        "regex": "`False` (default) literal · `True` regex",
    },
    sections=[
        S("pat / repl — literal replacement (default)", ["pat", "repl"],
          py('df["text"].str.replace("order", "ORDER").iloc[[0, 4, 8]].tolist()'),
          ),
        S("regex — pattern replacement", ["regex"],
          md("Mask numbers (order IDs, amounts) before embedding, so that similar tickets look similar:"),
          py('df["text"].str.replace(r"\\d+", "<NUM>", regex=True).iloc[[0, 13, 28, 29]].tolist()'),
          md("Without `regex=True`, the pattern is taken literally and nothing matches:"),
          py('df["text"].str.replace(r"\\d+", "<NUM>").iloc[0]'),
          md("Collapse repeated punctuation and whitespace, which is common in chat text:"),
          py('df["text"].str.replace(r"([?!])\\1+", r"\\1", regex=True).iloc[[10]].tolist()'),
          ),
        S("pat as a dict — many replacements in one call", ["pat"],
          md("A dict maps each pattern to its replacement. Here it's a tiny Banglish normalization table (common spelling variants → one form):"),
          py('''
norm = {"ase": "ache", "nai": "nei", "hoise": "hoyeche"}
df.loc[[1, 11, 27], "text"].str.replace(norm).tolist()
'''),
          md("Literal keys match **inside** words too: `ase` hits \"purch*ase*\". Add `regex=True` with word boundaries in the keys:"),
          py('''
s = pd.Series(["purchase ase?"])
s.str.replace(norm).tolist(), s.str.replace({r"\\base\\b": "ache"}, regex=True).tolist()
'''),
          md("With a dict, don't pass `repl`:"),
          py('df["text"].str.replace({"a": "b"}, "x")'),
          ),
        S("repl as a function — computed replacements", ["repl"],
          md("With `regex=True`, `repl` can be a function that receives each `re.Match`. Example: keep the last 2 digits of a number, mask the rest (partial PII masking):"),
          py('df["text"].str.replace(r"\\d+", lambda m: "*" * (len(m.group()) - 2) + m.group()[-2:], regex=True).iloc[[0, 28]].tolist()'),
          ),
        S("n — limit replacements per string", ["n"],
          py('pd.Series(["refund refund refund"]).str.replace("refund", "R", n=2).tolist()'),
          ),
        S("case / flags — case-insensitive", ["case", "flags"],
          py('df["text"].str.replace("app", "APP", case=False, regex=True).iloc[[3, 20]].tolist()'),
          py('''
import re
df["text"].str.replace("app", "APP", flags=re.IGNORECASE, regex=True).iloc[[3]].tolist()
'''),
          md("In pandas 3.1, `case=False` also works for literal (non-regex) replacement:"),
          py('df["text"].str.replace("app", "APP", case=False).iloc[[3, 19]].tolist()'),
          md("Note T018: \"applied\" became \"APPlied\". Literal replacement has no word boundaries; use a regex with `\\b` when that matters."),
          ),
    ],
    gotchas=[
        "To replace whole cell values (not substrings), use `Series.replace({'old': 'new'})` or `map`.",
        "Order matters with a dict: replacements run in sequence, so one replacement can create text another one then matches.",
    ],
)

# ============================================================== str.split
str_split = dict(
    slug="str_split", file="29_str_split", tier="weekly", title="Series.str.split", obj=pd.Series.str.split,
    url=DOC + "pandas.Series.str.split.html",
    what="Splits each string on a separator, into a list per row or into separate columns.",
    ladder="Turning `refund|urgent` tags into lists before `explode` (tag statistics, S17 taxonomies), whitespace tokenization baselines (S1, S32 tokens-per-word), and parsing composite IDs.",
    returns="A `Series` of lists, or a `DataFrame` with `expand=True`.",
    params={
        "pat": "separator string or regex (`None` = any whitespace)",
        "n": "max number of splits (`-1` = all)",
        "expand": "`True` = one column per piece (a DataFrame)",
        "regex": "`None` = auto (regex if `len(pat) > 1`), `True`, or `False`",
    },
    sections=[
        S("pat — the separator", ["pat"],
          py('df["tags"].str.split("|").head(5)'),
          md("Missing values stay missing. They are not turned into an empty list."),
          md("`pat=None` (default) splits on any run of whitespace. That's the simplest word tokenizer, enough for a words-per-ticket count:"),
          py('df["text"].str.split().str.len().groupby(df["lang"]).mean().round(2)'),
          ),
        S("expand — columns instead of lists", ["expand"],
          py('df["tags"].str.split("|", expand=True).head(5)'),
          md("Parse `created_at` into date and time columns:"),
          py('df["created_at"].str.split(" ", expand=True).set_axis(["date", "time"], axis=1).head(3)'),
          ),
        S("n — limit the number of splits", ["n"],
          md("Split only at the first separator. It's useful when the remainder may itself contain the separator:"),
          py('pd.Series(["billing|refund|urgent|vip"]).str.split("|", n=1, expand=True)'),
          ),
        S("regex — separator as a pattern", ["regex"],
          md("Split on several separators at once (pipe, comma or semicolon, with optional spaces):"),
          py('pd.Series(["refund, urgent;vip|late"]).str.split(r"\\s*[|,;]\\s*", regex=True).tolist()'),
          md("**Careful:** a multi-character `pat` is treated as a regex by default (`regex=None`). A single `|` is literal, but `'||'` would be the regex \"empty or empty\":"),
          py('''
s = pd.Series(["a||b"])
print(s.str.split("||").tolist())
print(s.str.split("||", regex=False).tolist())
'''),
          ),
        S("Getting pieces out of the lists", [],
          md("`.str[i]` picks an element from each list. `.str.len()` counts the pieces:"),
          py('df.assign(first_tag=df["tags"].str.split("|").str[0], n_tags=df["tags"].str.split("|").str.len())[["ticket_id", "first_tag", "n_tags"]].head(5)'),
          ),
    ],
    gotchas=[
        "Whitespace splitting is **not** what an LLM tokenizer does. For token counts, use the model's tokenizer (S3, S32).",
        "Lists in cells are fine for `explode` (file 30), but they break `drop_duplicates` and `groupby` keys (unhashable). Explode or join them back first.",
    ],
)

# ============================================================== explode
explode = dict(
    slug="explode", file="30_explode", tier="weekly", title="DataFrame.explode", obj=pd.DataFrame.explode,
    url=DOC + "pandas.DataFrame.explode.html",
    what="Turns each element of a list-like cell into its own row, repeating the other columns.",
    ladder="Tag/label statistics from multi-label data, one row per retrieved chunk or citation in RAG eval (S8, S11), and one row per tool call in agent traces (S13, S17).",
    returns="A `DataFrame` with more rows (index labels repeat).",
    params={
        "column": "column name, or list of names to explode together (their lists must have equal lengths)",
        "ignore_index": "renumber the result 0…n−1",
    },
    sections=[
        S("column — one list column", ["column"],
          py('''
t = df.drop_duplicates(subset="ticket_id").assign(tag=lambda d: d["tags"].str.split("|"))
e = t.explode("tag")
print(len(t), "tickets →", len(e), "ticket-tag rows")
e[["ticket_id", "tag"]].head(5)
'''),
          md("Now tag statistics are a one-liner. Which tags appear most, and how accurate is the model on each?"),
          py('''
e.dropna(subset=["gold"]).assign(correct=lambda d: d.gold == d.pred).groupby("tag")["correct"].agg(n="size", acc="mean").sort_values("n", ascending=False).head(6).round(2)
'''),
          md("Missing values and empty lists both become a single row with NaN. They are not dropped:"),
          py('pd.DataFrame({"id": [1, 2, 3], "x": [["a", "b"], [], None]}).explode("x")'),
          ),
        S("column — several list columns together", ["column"],
          md("RAG traces often store parallel lists: retrieved chunk IDs and their scores. Explode both at once so they stay paired:"),
          py('''
rag = pd.DataFrame({
    "question": ["refund policy?", "delivery time?"],
    "chunk_id": [["c12", "c7", "c3"], ["c40", "c41"]],
    "score":    [[0.91, 0.84, 0.55], [0.88, 0.80]],
})
rag.explode(["chunk_id", "score"])
'''),
          md("If the lists' lengths don't match row by row, it raises:"),
          py('rag.assign(score=[[0.9], [0.8, 0.7]]).explode(["chunk_id", "score"])'),
          ),
        S("ignore_index — renumber", ["ignore_index"],
          py('rag.explode("chunk_id", ignore_index=True)[["question", "chunk_id"]]'),
          md("Without it, the index repeats (0, 0, 0, 1, 1). Keeping it lets you `groupby(level=0)` to go back to one row per question."),
          ),
    ],
    gotchas=[
        "Exploded values keep `object` dtype; cast with `astype` if you need numbers (`score` above).",
        "Exploding several large list columns one after another multiplies rows (a Cartesian product). Explode them together.",
    ],
)

# ============================================================== sample
sample = dict(
    slug="sample", file="31_sample", tier="weekly", title="DataFrame.sample", obj=pd.DataFrame.sample,
    url=DOC + "pandas.DataFrame.sample.html",
    what="Returns random rows (or columns), with or without replacement.",
    ladder="Shuffling before a split (S1, S22), drawing hand-check samples (\"20 random removed docs per filter\", S32), and **bootstrap confidence intervals** (S5: resample with replacement, recompute the metric).",
    returns="A `DataFrame` with the sampled rows (original labels kept).",
    params={
        "n": "number of items to draw (can't combine with `frac`)",
        "frac": "fraction of items to draw (`1` = shuffle everything; `>1` needs `replace=True`)",
        "replace": "sample with replacement (the same row can appear several times)",
        "weights": "column name or array: probability weight per row",
        "random_state": "seed (int) or `np.random.Generator` for reproducible draws",
        "axis": "`0` sample rows (default) · `1` sample columns",
        "ignore_index": "renumber the result 0…n−1",
    },
    sections=[
        S("n / frac — how many", ["n", "frac"],
          py('df.sample(n=3, random_state=0)[["ticket_id", "gold", "pred"]]'),
          py('len(df.sample(frac=0.25, random_state=0))'),
          md("`frac=1` is a full shuffle, the first step of a random split:"),
          py('df.sample(frac=1, random_state=0)["ticket_id"].head(5).tolist()'),
          py('df.sample(n=3, frac=0.5)'),
          ),
        S("random_state — reproducibility", ["random_state"],
          md("Same seed, same rows. Every sample in an experiment should be seeded so results can be reproduced:"),
          py('df.sample(3, random_state=7).index.tolist(), df.sample(3, random_state=7).index.tolist()'),
          md("A NumPy `Generator` works too, and it advances between calls:"),
          py('''
rng = np.random.default_rng(42)
df.sample(3, random_state=rng).index.tolist(), df.sample(3, random_state=rng).index.tolist()
'''),
          ),
        S("replace — bootstrap confidence intervals", ["replace"],
          md("With replacement, a row can be picked several times. Resample the labelled set 2,000 times with replacement, recompute accuracy each time, and take the 2.5th/97.5th percentiles. That's a 95% bootstrap CI, the core of S5:"),
          py('''
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d.gold == d.pred)
rng = np.random.default_rng(0)
boot = [lab.sample(frac=1, replace=True, random_state=rng)["correct"].mean() for _ in range(2000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"accuracy {lab.correct.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]  (n={len(lab)})")
'''),
          md("With only 30 labelled items the interval is wide, roughly ±0.15. That's why S5 asks for a 200-item golden set."),
          py('len(df.sample(frac=2, random_state=0))'),
          ),
        S("weights — non-uniform sampling", ["weights"],
          md("Oversample low-confidence predictions for human review. Rows under 0.7 confidence get 10× the weight:"),
          py('''
w = np.where(df["confidence"] < 0.7, 10, 1)
picked = df.sample(n=8, weights=w, random_state=0)
print("share < 0.7 in sample:", (picked["confidence"] < 0.7).mean(), " in data:", round((df["confidence"] < 0.7).mean(), 3))
'''),
          md("Remember the sample is now biased on purpose. Metrics computed on it must be re-weighted, or they overstate the error rate."),
          md("A column name works too:"),
          py('df.assign(w=1 - df["confidence"]).sample(n=2, weights="w", random_state=0)[["ticket_id", "confidence"]]'),
          ),
        S("Stratified samples — per group", [],
          md("`groupby(...).sample(...)` draws the same number from every group, which is useful for a balanced review set:"),
          py('df.groupby("lang").sample(n=2, random_state=0)[["ticket_id", "lang"]]'),
          ),
        S("axis — sample columns", ["axis"],
          py('df.sample(n=3, axis=1, random_state=0).columns.tolist()'),
          ),
        S("ignore_index — renumber", ["ignore_index"],
          py('df.sample(3, random_state=0, ignore_index=True)[["ticket_id"]]'),
          ),
    ],
    gotchas=[
        "Without `random_state`, every run gives different rows and your numbers can't be reproduced.",
        "For train/test splits on data with repeated IDs (T007, T015), sample **IDs** and then select rows, or the same ticket lands on both sides.",
    ],
)

SPECS = [concat, str_contains, str_replace, str_split, explode, sample]
