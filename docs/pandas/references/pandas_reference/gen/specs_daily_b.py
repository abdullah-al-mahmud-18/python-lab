import pandas as pd
from h import S, md, py, norun

DOC = "https://pandas.pydata.org/docs/reference/api/"
COLS = '["ticket_id", "gold", "pred", "confidence", "model"]'

# ============================================================== head
head = dict(
    slug="head", file="05_head", tier="daily", title="DataFrame.head", obj=pd.DataFrame.head,
    url=DOC + "pandas.DataFrame.head.html",
    what="Returns the first `n` rows. Its twin `tail(n)` returns the last `n`. Both only look; they never change the data.",
    ladder="The first thing you run after every load or transform, in every Python stage, to check the columns and values are what you expect.",
    returns="A `DataFrame` with at most `n` rows (same columns).",
    params={"n": "number of rows; negative `n` = all rows **except** the last `|n|`"},
    sections=[
        S("n — how many rows", ["n"],
          py(f"df[{COLS}].head()"),
          py(f"df[{COLS}].head(2)"),
          md("A negative `n` returns everything **except** the last `|n|` rows. Here 32 − 29 = 3 rows:"),
          py(f"df[{COLS}].head(-29)"),
          md("`n` larger than the frame just returns the whole frame, with no error:"),
          py("len(df.head(1000))"),
          md("`tail` mirrors `head`:"),
          py(f"df[{COLS}].tail(3)"),
          md("A negative `n` in `tail` drops the **first** `|n|` rows:"),
          py("df.tail(-29)[['ticket_id']]"),
          ),
        S("Patterns you'll actually use", [],
          md("Peek at a random sample instead of only the top rows, which are often sorted or atypical:"),
          py(f"df[{COLS}].sample(3, random_state=0)"),
          md("Top-k after sorting. `head` is cheap because it doesn't copy the whole frame:"),
          py(f"df.sort_values('confidence')[{COLS}].head(3)        # 3 least confident predictions"),
          md("`head` per group: the first ticket of each language:"),
          py("df.groupby('lang').head(1)[['ticket_id', 'lang', 'text']]"),
          ),
    ],
    gotchas=["`head` returns a new object; with Copy-on-Write (pandas 3) changing it never changes `df`."],
)

# ============================================================== info
info = dict(
    slug="info", file="06_info", tier="daily", title="DataFrame.info", obj=pd.DataFrame.info,
    url=DOC + "pandas.DataFrame.info.html",
    what="Prints a summary: index range, each column's non-null count and dtype, and memory use.",
    ladder="Right after loading any dataset: it's the fastest way to see missing values and wrong types (numbers read as text, IDs read as numbers) before they break an eval.",
    returns="`None`. It prints, or writes to `buf`.",
    params={
        "verbose": "`True` = one line per column; `False` = short summary only",
        "buf": "where to write (default `sys.stdout`); any object with `.write()`",
        "max_cols": "above this many columns, switch to the short summary",
        "memory_usage": "`True`, `False`, or `'deep'` (measure strings exactly)",
        "show_counts": "show the non-null counts (`True`/`False`)",
    },
    sections=[
        S("Default output", [],
          py("df.info()"),
          md("Read it like this: `gold` has 30 non-null of 32, so 2 tickets are unlabelled. `latency_ms` is `float64` with 31 non-null: the one missing value (a timeout) forced floats. `tags` has 28, so 4 tickets have no tags."),
          ),
        S("verbose / max_cols — long or short", ["verbose", "max_cols"],
          md("For wide frames (embedding columns, one-hot features) the per-column list is noise:"),
          py("df.info(verbose=False)"),
          md("`max_cols` switches to the short form automatically when there are more columns than this:"),
          py("df.info(max_cols=5)"),
          ),
        S("memory_usage — how much RAM", ["memory_usage"],
          md("The default is an estimate; `'deep'` inspects every string, so it's exact but slower. Check it before deciding a dataset is \"too big for pandas\":"),
          py("df.info(memory_usage='deep', verbose=False)"),
          py("df.info(memory_usage=False, verbose=False)"),
          md("Per column, in bytes:"),
          py("df.memory_usage(deep=True).sort_values(ascending=False).head(4)"),
          ),
        S("show_counts — non-null counts", ["show_counts"],
          md("On very large frames counting nulls costs time, so pandas may skip it. `show_counts=True` forces the counts; `False` hides them:"),
          py("df[['ticket_id', 'gold', 'latency_ms']].info(show_counts=False)"),
          ),
        S("buf — capture the text", ["buf"],
          md("Useful to put the summary in a log file or a README:"),
          py('''
import io
b = io.StringIO()
df[["gold", "latency_ms"]].info(buf=b)
text = b.getvalue()
print(text.splitlines()[-1])
'''),
          ),
    ],
    gotchas=[
        "`info()` returns `None`. Don't write `x = df.info()`.",
        "For counts you can use in code: `df.isna().sum()` (missing per column) and `df.dtypes`.",
    ],
)

# ============================================================== value_counts
value_counts = dict(
    slug="value_counts", file="07_value_counts", tier="daily", title="Series.value_counts", obj=pd.Series.value_counts,
    url=DOC + "pandas.Series.value_counts.html",
    what="Counts how many times each distinct value appears, sorted from most to least common.",
    ladder="Label distribution and class imbalance (S1: \"85% billing\" → report macro-F1), error-type counts in failure taxonomies (S17), language mix in Bangla data (S32).",
    returns="A `Series`: index = distinct values, values = counts (or proportions). Its name is `count` (or `proportion`).",
    params={
        "normalize": "return proportions (sum to 1) instead of counts",
        "sort": "sort by frequency (`False` = order of first appearance)",
        "ascending": "least common first",
        "bins": "for numeric data: count values in this many equal-width bins",
        "dropna": "`False` = also count missing values",
    },
    sections=[
        S("Default", [],
          py("df['gold'].value_counts()"),
          md("That's 30 values: the 2 unlabelled tickets (`NaN`) are not counted by default."),
          ),
        S("normalize — proportions", ["normalize"],
          md("Class balance at a glance. This is the number that tells you whether accuracy is meaningful:"),
          py("df['gold'].value_counts(normalize=True).round(3)"),
          ),
        S("dropna — count missing values too", ["dropna"],
          py("df['gold'].value_counts(dropna=False)"),
          md("With `normalize=True`, `dropna` also changes the denominator (32 instead of 30):"),
          py("df['gold'].value_counts(normalize=True, dropna=False).round(3)"),
          ),
        S("sort / ascending — order", ["sort", "ascending"],
          py("df['pred'].value_counts(ascending=True)"),
          md("`sort=False` keeps the order in which values first appear:"),
          py("df['pred'].value_counts(sort=False)"),
          md("To order by label instead of count, sort the index afterwards:"),
          py("df['pred'].value_counts().sort_index()"),
          ),
        S("bins — numeric histograms", ["bins"],
          md("`bins=n` splits the numeric range into n equal-width intervals. It's a quick confidence histogram; the intervals print as `(low, high]`:"),
          py("df['confidence'].value_counts(bins=4, sort=False)"),
          md("For bins you choose (e.g. calibration buckets), use `pd.cut` (file 45) and then `value_counts`."),
          ),
        S("Patterns you'll use", [],
          md("Counting **combinations**: `DataFrame.value_counts` counts row tuples, which is the long-form confusion matrix:"),
          py("df.value_counts(['gold', 'pred']).head(6)"),
          md("Errors only: which mistakes are most common?"),
          py("df.loc[df['gold'] != df['pred']].value_counts(['gold', 'pred'])"),
          md("That's the 6 real errors. But the filter itself kept **8** rows: `!=` is `True` when `gold` is NaN, so the 2 unlabelled tickets passed it, and `value_counts` hid them only because `dropna=True`. Anything that counts rows directly, like `len()` or an error rate, would be wrong:"),
          py("len(df.loc[df['gold'] != df['pred']]), len(df.loc[df['gold'].notna() & (df['gold'] != df['pred'])])"),
          ),
    ],
    gotchas=[
        "`df['col'].value_counts()` vs `df.value_counts(['a', 'b'])`: the first counts single values, the second counts combinations.",
        "Comparisons with NaN are always unequal (`NaN != 'x'` is `True`), so exclude unlabelled rows before computing error counts.",
    ],
)

# ============================================================== loc
loc = dict(
    slug="loc", file="08_loc", tier="daily", title="DataFrame.loc", obj=None,
    sig_text="df.loc[row_selector]\ndf.loc[row_selector, column_selector]\ndf.loc[row_selector, column_selector] = value",
    url=DOC + "pandas.DataFrame.loc.html",
    what="Selects (or sets) rows and columns **by label**: index labels, column names, or boolean masks.",
    ladder="Every filter you write: wrong predictions, low-confidence tickets, one language, one model. It's also the safe way to set values (`df.loc[mask, 'col'] = …`).",
    returns="A scalar, `Series` or `DataFrame`, depending on what you select. Assignment returns nothing and changes `df` itself.",
    intro="""
`loc` is an **indexer**, not a function call, so it has no keyword parameters. Instead it accepts several kinds of input in the square brackets. Each section below covers one input form. The first part selects rows; after the comma come the columns.
""",
    params={
        "label": "one index label → that row (as a Series)",
        "list of labels": "several rows/columns, in the order you give",
        "slice 'a':'b'": "label range, **both ends included**",
        "boolean mask": "a `True`/`False` Series aligned on the index",
        "callable": "a function of the DataFrame that returns any of the above",
        "row, col tuple": "select rows and columns at once",
        "assignment": "`df.loc[rows, cols] = value` sets values",
    },
    sections=[
        S("A single label", [],
          md("The default index is 0…31, so labels look like positions here. Use `ticket_id` as the index to see real labels:"),
          py('''
t = df.drop_duplicates().set_index("ticket_id")
t.loc["T006", ["text", "gold", "pred"]]
'''),
          md("This returns a Series. Wrap the label in a list (`[[...]]`) to keep a DataFrame:"),
          py('t.loc[["T006"], ["gold", "pred"]]'),
          md("A missing label raises `KeyError`:"),
          py('t.loc["T999"]'),
          md("`T015` appears twice (two models), so even a single label returns 2 rows:"),
          py('t.loc["T015", ["model", "confidence"]]'),
          ),
        S("A list of labels", [],
          py('t.loc[["T011", "T001", "T024"], ["gold", "pred", "confidence"]]'),
          md("Rows come back in **your** order. Any missing label raises `KeyError` (use `.reindex` if you want NaN rows instead)."),
          ),
        S("A label slice — inclusive", [],
          md("Unlike Python slicing, `loc` includes **both** ends:"),
          py('t.loc["T003":"T005", ["gold", "pred"]]'),
          md("Column slices work the same way, by column order:"),
          py('t.loc["T003":"T004", "gold":"model"]'),
          md("Slicing by label needs a sorted (or unique) index, otherwise pandas can't tell where `T003` starts and ends."),
          ),
        S("A boolean mask — the everyday filter", [],
          md("The mask is a Series of `True`/`False` with the same index. Combine conditions with `&` (and), `|` (or) and `~` (not), and **wrap each condition in parentheses**:"),
          py(f'''
wrong = df["gold"].notna() & (df["gold"] != df["pred"])
df.loc[wrong, {COLS}]
'''),
          py(f'df.loc[(df["model"] == "llm") & (df["confidence"] < 0.6), {COLS}]'),
          md("Without parentheses, `&` binds tighter than `==` and you get an error:"),
          py('df.loc[df["model"] == "llm" & df["confidence"] < 0.6]'),
          md("`~` negates a mask: everything that is **not** Banglish:"),
          py('df.loc[~(df["lang"] == "banglish"), "lang"].unique()'),
          ),
        S("A callable", [],
          md("A function that receives the current DataFrame. It's useful in method chains, where the intermediate frame has no variable name:"),
          py(f'''
(df.assign(correct=lambda d: d["gold"] == d["pred"])
   .loc[lambda d: ~d["correct"] & d["gold"].notna(), ["ticket_id", "gold", "pred"]])
'''),
          ),
        S("Rows and columns together", [],
          md("Row selector, comma, column selector. `:` means \"all\":"),
          py('df.loc[:2, ["ticket_id", "model"]]'),
          md("On the default integer index, `:2` is a **label** slice, so it includes label 2 (3 rows). `iloc[:2]` would give 2 rows."),
          py('df.loc[df["lang"] == "banglish", "text"].head(3)'),
          ),
        S("Setting values", [],
          md("`loc` on the left of `=` changes the frame. Typical use: flag rows for human review."),
          py(f'''
d = df.copy()
d["needs_review"] = False
d.loc[d["confidence"] < 0.6, "needs_review"] = True
d.loc[d["needs_review"], ["ticket_id", "confidence", "needs_review"]]
'''),
          md("Assigning to a column that doesn't exist creates it; rows not selected get NaN:"),
          py('''
d.loc[d["model"] == "llm", "provider"] = "groq"
d["provider"].value_counts(dropna=False)
'''),
          md("**Chained assignment never works in pandas 3** (Copy-on-Write). `d[mask]['col'] = …` changes a temporary copy, not `d`, and pandas warns you:"),
          py('''
d[d["confidence"] < 0.6]["needs_review"] = "maybe"
d["needs_review"].unique()
'''),
          ),
    ],
    gotchas=[
        "`loc` slices include the end label; `iloc` slices exclude the end position.",
        "Use `.notna()` in masks when comparing columns that may contain NaN.",
        "Always do assignment in one step, `df.loc[mask, 'col'] = value`, never `df[mask]['col'] = value`.",
    ],
)

# ============================================================== iloc
iloc = dict(
    slug="iloc", file="09_iloc", tier="daily", title="DataFrame.iloc", obj=None,
    sig_text="df.iloc[row_positions]\ndf.iloc[row_positions, column_positions]\ndf.iloc[row_positions, column_positions] = value",
    url=DOC + "pandas.DataFrame.iloc.html",
    what="Selects (or sets) rows and columns **by integer position** (0 = first), ignoring the labels.",
    ladder="Taking the first/last k rows after sorting, positional train/test splits, and grabbing a single cell in tests.",
    returns="A scalar, `Series` or `DataFrame`, depending on the selection.",
    intro="""
`iloc` is an indexer like `loc`, so there are no keyword parameters; each section is one accepted input form. The rule to remember: **`loc` = labels, `iloc` = positions.**
""",
    params={
        "int": "one position (negative counts from the end)",
        "list of ints": "several positions, in your order",
        "slice a:b": "position range, **end excluded** (like Python lists)",
        "boolean array": "NumPy array / list of `True`/`False` (**not** a Series)",
        "callable": "a function of the DataFrame returning any of the above",
        "row, col tuple": "rows and columns at once",
        "assignment": "`df.iloc[i, j] = value` sets values",
    },
    sections=[
        S("A single position", [],
          py("df.iloc[0]"),
          py("df.iloc[-1][['ticket_id', 'text']]     # last row"),
          md("Out-of-range positions raise `IndexError`:"),
          py("df.iloc[100]"),
          ),
        S("A list of positions", [],
          py("df.iloc[[0, 5, 11], [0, 5, 6]]"),
          md("Positions are counted after any filtering. Here, the 2nd row **of the filtered frame**:"),
          py("df[df['model'] == 'llm'].iloc[[1], [0, 8]]"),
          ),
        S("A slice — end excluded", [],
          py("df.iloc[:3, :4]"),
          py("df.iloc[-3:, [0, 6]]                 # last 3 rows"),
          py("df.iloc[::8, [0]]                    # every 8th row"),
          md("Out-of-range slices are clipped, with no error (unlike a single position):"),
          py("df.iloc[30:100, [0]]"),
          ),
        S("Why iloc ≠ loc after filtering", [],
          md("Filtering keeps the original labels, so labels and positions stop matching:"),
          py('''
w = df[df["confidence"] < 0.6]
print(w.index.tolist())
print(w.iloc[0]["ticket_id"], "← position 0")
print(w.loc[5]["ticket_id"], "← label 5")
'''),
          py("w.loc[0]"),
          ),
        S("A boolean array", [],
          md("A NumPy array or list of booleans always works:"),
          py("df.iloc[(df['confidence'] > 0.93).to_numpy(), [0, 7]]"),
          md("A boolean **Series** is accepted only when the index is integer-based, as with the default `RangeIndex`. With a label index such as `ticket_id` it raises, so add `.to_numpy()` and stop worrying about it:"),
          py("t = df.set_index('ticket_id')\nt.iloc[t['confidence'] > 0.93]"),
          py("t.iloc[(t['confidence'] > 0.93).to_numpy(), [6]]"),
          ),
        S("A callable", [],
          py("df.sort_values('latency_ms', ascending=False).iloc[lambda d: [0, 1], [0, 9]]"),
          ),
        S("Positional train / test split", [],
          md("Shuffle once with a fixed seed, then cut by position:"),
          py('''
shuffled = df.sample(frac=1, random_state=42)
cut = int(len(shuffled) * 0.8)
train, test = shuffled.iloc[:cut], shuffled.iloc[cut:]
len(train), len(test)
'''),
          md("This split is leaky: T007 is duplicated, and T015 appears twice. Deduplicate (file 20) or split by `ticket_id` before splitting, or the same ticket can land in both sets."),
          ),
        S("Setting values", [],
          py('''
d = df.copy()
d.iloc[0, d.columns.get_loc("gold")] = "refund"
d.iloc[:2, [0, 5]]
'''),
          md("`d.columns.get_loc(name)` turns a column name into its position, so you don't hard-code numbers."),
          ),
    ],
    gotchas=[
        "`df.iloc[:3]` is 3 rows; `df.loc[:3]` is 4 rows on a 0-based integer index.",
        "Scalar access is faster with `df.iat[i, j]` (positions) or `df.at[label, col]` (labels).",
    ],
)

# ============================================================== query
query = dict(
    slug="query", file="10_query", tier="daily", title="DataFrame.query", obj=pd.DataFrame.query,
    url=DOC + "pandas.DataFrame.query.html",
    what="Filters rows with a boolean expression written as a **string**, e.g. `\"model == 'llm' and confidence < 0.6\"`.",
    ladder="Readable filters in error analysis (S5, S11, S17) and benchmark slicing (S25). Same result as `loc` with a mask, but shorter for multi-condition filters.",
    returns="A filtered `DataFrame` (or `None` with the deprecated `inplace=True`).",
    params={
        "expr": "the condition as a string; `@name` refers to a Python variable",
        "parser": "`'pandas'` (default; `and`/`or` allowed, sensible precedence) or `'python'`",
        "engine": "`'numexpr'` (default if installed; fast on big frames) or `'python'`",
        "local_dict": "dict of local variables for `@name`",
        "global_dict": "dict of global variables for `@name`",
        "resolvers": "extra mappings for bare names (looked up like columns)",
        "level": "how many call frames up to look for `@` variables",
        "inplace": "**deprecated in 3.1** — reassign instead",
    },
    sections=[
        S("expr — the condition", ["expr"],
          py(f'df.query("model == \'llm\' and confidence < 0.6")[{COLS}]'),
          md("Compare it with the `loc` version: same rows, more brackets:"),
          py(f'df.loc[(df["model"] == "llm") & (df["confidence"] < 0.6), {COLS}]'),
          md("`@` uses a Python variable, and lists work with `in`:"),
          py('''
threshold = 0.6
langs = ["banglish"]
df.query("confidence < @threshold and lang in @langs")[["ticket_id", "lang", "confidence"]]
'''),
          md("Comparing two columns, plus a NaN check (`gold == gold` is `False` for NaN):"),
          py('df.query("gold != pred and gold == gold")[["ticket_id", "gold", "pred"]]'),
          md("A column name with spaces or symbols needs backticks:"),
          py('df.rename(columns={"latency_ms": "latency (ms)"}).query("`latency (ms)` > 800")[["ticket_id", "latency (ms)"]]'),
          md("String methods work inside the expression:"),
          py('df.query("text.str.contains(\'refund\', case=False)")[["ticket_id", "text"]]'),
          ),
        S("parser — pandas or python syntax", ["parser"],
          md("With the default `'pandas'` parser, `&`/`|` have the *same* low precedence as `and`/`or`, so you need fewer parentheses. With `'python'`, `&` binds tighter than `<`, as in normal Python, so the same string means something else and fails:"),
          py('df.query("confidence > 0.9 & model == \'llm\'")[["ticket_id", "confidence", "model"]]'),
          py('df.query("confidence > 0.9 & model == \'llm\'", parser="python")'),
          ),
        S("engine — numexpr or python", ["engine"],
          md("`numexpr` compiles the expression and is faster on large frames (100k+ rows); on small frames there's no difference. Results are identical:"),
          py('''
a = df.query("confidence > 0.9", engine="numexpr")
b = df.query("confidence > 0.9", engine="python")
a.equals(b), len(a)
'''),
          ),
        S("local_dict / global_dict — variables from a dict", ["local_dict", "global_dict"],
          md("Pass variables explicitly instead of relying on what's in scope. That's useful when filters come from a config file:"),
          py('''
cfg = {"min_conf": 0.9, "m": "tfidf"}
df.query("confidence >= @min_conf and model == @m", local_dict=cfg)[["ticket_id", "confidence", "model"]]
'''),
          py('df.query("confidence >= @min_conf", global_dict={"min_conf": 0.95})[["ticket_id", "confidence"]]'),
          ),
        S("resolvers — extra bare names", ["resolvers"],
          md("Names in `resolvers` are used *without* `@`, exactly like column names. You rarely need this; it helps when injecting a lookup table:"),
          py('df.query("confidence > cutoff", resolvers=[{"cutoff": 0.94}])[["ticket_id", "confidence"]]'),
          ),
        S("level — where @variables are looked up", ["level"],
          md("When a helper function calls `query`, `@x` is looked up in the helper's own frame. `level=1` looks one frame up, in the caller:"),
          py('''
def filt(d, expr, level=0):
    return d.query(expr, level=level)

def analysis():
    cutoff = 0.95
    return filt(df, "confidence > @cutoff", level=1)[["ticket_id", "confidence"]]

analysis()
'''),
          py('''
def analysis_wrong():
    cutoff = 0.95
    return filt(df, "confidence > @cutoff")
analysis_wrong()
'''),
          ),
        S("inplace — deprecated", ["inplace"],
          py('''
d = df.copy()
d.query("model == 'llm'", inplace=True)
len(d)
'''),
          md("Write `d = d.query(...)` instead."),
          ),
    ],
    gotchas=[
        "Expressions are strings, so typos in column names fail only at runtime (`UndefinedVariableError`).",
        "Never build `expr` from untrusted user input; prefer `loc` with masks there.",
    ],
)

# ============================================================== sort_values
sort_values = dict(
    slug="sort_values", file="11_sort_values", tier="daily", title="DataFrame.sort_values", obj=pd.DataFrame.sort_values,
    url=DOC + "pandas.DataFrame.sort_values.html",
    what="Sorts rows by one or more columns (or columns by a row, with `axis=1`).",
    ladder="Ranking: least-confident predictions for review (S3 cascade threshold), slowest requests (S20), best runs in a leaderboard (S31).",
    returns="A sorted `DataFrame` (or `None` with the deprecated `inplace=True`).",
    params={
        "by": "column name or list of names to sort by",
        "axis": "`0` sort rows (default) · `1` sort columns by the values in a row",
        "ascending": "`True`/`False`, or a list with one bool per `by` column",
        "inplace": "**deprecated in 3.1** — reassign instead",
        "kind": "algorithm: `'quicksort'`, `'mergesort'`, `'heapsort'`, `'stable'`",
        "na_position": "`'last'` (default) or `'first'` for NaN",
        "ignore_index": "renumber the result 0…n−1",
        "key": "function applied to each `by` column before sorting",
    },
    sections=[
        S("by / ascending — what and which direction", ["by", "ascending"],
          py(f"df.sort_values('confidence')[{COLS}].head(4)"),
          py(f"df.sort_values('confidence', ascending=False)[{COLS}].head(3)"),
          md("Several columns, each with its own direction: by model A→Z, then by confidence high→low within each model:"),
          py("df.sort_values(['model', 'confidence'], ascending=[True, False])[['model', 'ticket_id', 'confidence']].head(5)"),
          ),
        S("na_position — where NaN goes", ["na_position"],
          md("The timed-out request (T021, latency NaN) goes last by default, whatever the direction:"),
          py("df.sort_values('latency_ms', ascending=False)[['ticket_id', 'latency_ms']].tail(2)"),
          py("df.sort_values('latency_ms', na_position='first')[['ticket_id', 'latency_ms']].head(2)"),
          ),
        S("ignore_index — renumber", ["ignore_index"],
          py("df.sort_values('confidence', ignore_index=True)[['ticket_id', 'confidence']].head(3)"),
          ),
        S("kind — stable sorts", ["kind"],
          md("When values tie, a **stable** sort keeps their original order. `'quicksort'` (default) is not guaranteed stable for single columns; multi-column sorts are always stable. That matters when you sort twice in steps:"),
          py('''
ties = df[df["confidence"].isin([0.83, 0.87, 0.94])][["ticket_id", "model", "confidence"]]
ties.sort_values("model", kind="stable")
'''),
          ),
        S("key — transform before comparing", ["key"],
          md("`key` receives each `by` column as a Series and returns a Series to sort by. Here: case-insensitive text, then by text length:"),
          py("df.sort_values('text', key=lambda s: s.str.lower())[['ticket_id', 'text']].head(3)"),
          py("df.sort_values('text', key=lambda s: s.str.len())[['ticket_id', 'text']].head(3)"),
          md("Custom order for labels (e.g. a severity ranking):"),
          py('''
order = {"technical": 0, "account": 1, "billing": 2, "delivery": 3}
df.sort_values("pred", key=lambda s: s.map(order))["pred"].drop_duplicates().tolist()
'''),
          ),
        S("axis — sort columns instead of rows", ["axis"],
          md("Rare: reorder **columns** by the values of a row. Here the metric columns of a small table are ordered by the `llm` row:"),
          py('''
m = pd.DataFrame({"billing": [0.8, 0.9], "account": [0.9, 1.0], "technical": [0.6, 0.5]}, index=["tfidf", "llm"])
m.sort_values("llm", axis=1, ascending=False)
'''),
          ),
        S("inplace — deprecated", ["inplace"],
          py('''
d = df.copy()
d.sort_values("confidence", inplace=True)
d["ticket_id"].iloc[0]
'''),
          ),
    ],
    gotchas=[
        "To sort by the **index**, use `sort_index()`.",
        "For just the top/bottom k rows, `nlargest`/`nsmallest` (file 38) is faster than sorting everything.",
    ],
)

SPECS = [head, info, value_counts, loc, iloc, query, sort_values]
