# `DataFrame.apply`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.apply.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Calls a function on each **column** (`axis=0`) or each **row** (`axis=1`) and combines the results.

**Where you'll use it in the ladder:** Row-wise logic that needs several columns: build a prompt from text + metadata (S3), score an answer against its reference (S11), decide routing from confidence + language (S26).

**Returns:** A `Series` or `DataFrame`, depending on what the function returns and on `result_type`.

```python
DataFrame.apply(
    func,
    axis=0,
    raw=False,
    result_type=None,
    args=(),
    by_row='compat',
    engine=None,
    engine_kwargs=None,
    **kwargs,
)
```

`apply` is flexible but slow, because it's a Python loop. Prefer vectorized operations (`df['a'] * df['b']`, `.str`, `np.where`) when you can, and keep `apply` for logic that really needs a Python function.

## Setup (same in every file)

```python
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 45)

df = pd.read_csv("tickets.csv")      # 32 rows — see 00_dataset.md
teams = pd.read_csv("teams.csv")     # 4-row lookup table (label → team, SLA)
```

Outputs below come from running each block **in order** on pandas 3.1.1. Long results are trimmed with `.head()` or a column selection *in the code itself*, so what you see is exactly what that code prints.

## 1. func / axis=0 — one call per column

```python
df[["confidence", "latency_ms", "tokens"]].apply(lambda col: col.max() - col.min())
```

```
confidence      0.48
latency_ms    892.00
tokens        280.00
dtype: float64
```

## 2. axis=1 — one call per row

The function receives each row as a Series and can read any column by name. Example: build the LLM prompt for each ticket:

```python
def make_prompt(row):
    return f"[{row['lang']}/{row['channel']}] Classify: {row['text']}"
df.apply(make_prompt, axis=1).head(3)
```

```
0    [en/email] Classify: Refund not received ...
1    [banglish/chat] Classify: amar parcel ekh...
2    [banglish/facebook] Classify: password re...
dtype: str
```

A routing rule that needs two columns:

```python
def route(row):
    if row["confidence"] >= 0.8:
        return "auto"
    return "human" if row["lang"] == "banglish" else "llm-retry"
df.assign(route=df.apply(route, axis=1))["route"].value_counts()
```

```
route
auto         16
human         9
llm-retry     7
Name: count, dtype: int64
```

The vectorized version is equivalent and much faster on big frames:

```python
import numpy as np
v = np.where(df["confidence"] >= 0.8, "auto", np.where(df["lang"] == "banglish", "human", "llm-retry"))
(v == df.apply(route, axis=1)).all()
```

```
True
```

## 3. result_type — shape of row-wise results

If the function returns a list or tuple per row, by default you get a Series of lists. `'expand'` turns them into columns:

```python
df.head(3).apply(lambda r: (r["gold"], r["pred"]), axis=1)
```

```
0      (billing, billing)
1    (delivery, delivery)
2      (account, account)
dtype: object
```

```python
df.head(3).apply(lambda r: (r["gold"], r["pred"]), axis=1, result_type="expand")
```

```
          0         1
0   billing   billing
1  delivery  delivery
2   account   account
```

Returning a **Series** names the new columns. That's the cleanest way to compute several values per row:

```python
df.head(3).apply(lambda r: pd.Series({"n_words": len(r["text"].split()), "is_err": r["gold"] != r["pred"]}), axis=1)
```

```
   n_words  is_err
0        6   False
1        5   False
2        6   False
```

`'broadcast'` keeps the original shape and columns, filling them with the function's result:

```python
df[["confidence", "cost_usd"]].head(3).apply(lambda r: r.max(), axis=1, result_type="broadcast")
```

```
   confidence  cost_usd
0        0.92      0.92
1        0.81      0.81
2        0.77      0.77
```

`'reduce'` forces a Series even when the function returns lists:

```python
df.head(2).apply(lambda r: [r["gold"], r["pred"]], axis=1, result_type="reduce")
```

```
0      [billing, billing]
1    [delivery, delivery]
dtype: object
```

## 4. raw — NumPy arrays instead of Series

With `raw=True` the function gets a plain `ndarray`, with no labels and no per-call Series construction, so it's faster. Use it only for numeric logic that doesn't need column names:

```python
df[["confidence", "latency_ms"]].apply(lambda a: type(a).__name__, raw=True)
```

```
confidence    ndarray
latency_ms    ndarray
dtype: str
```

```python
df[["confidence", "tokens"]].apply(lambda a: a.mean(), raw=True)
```

```
confidence      0.759375
tokens        122.375000
dtype: float64
```

## 5. args / **kwargs — extra arguments

```python
def above(col, cut, scale=1.0):
    return (col * scale > cut).mean()
df[["confidence"]].apply(above, args=(0.8,))
```

```
confidence    0.5
dtype: float64
```

```python
df[["confidence"]].apply(above, args=(80,), scale=100)
```

```
confidence    0.5
dtype: float64
```

## 6. by_row — lists/dicts of functions

This only matters when `func` is a list or dict of *callables*. With `'compat'` (default), pandas first tries to apply each function element by element; `False` hands each function the whole column:

```python
df[["confidence"]].head(3).apply([lambda x: x * 100], by_row="compat")
```

```
  confidence
    <lambda>
0       92.0
1       81.0
2       77.0
```

```python
df[["confidence"]].head(3).apply([lambda s: s / s.max()], by_row=False)
```

```
  confidence
    <lambda>
0   1.000000
1   0.880435
2   0.836957
```

## 7. engine / engine_kwargs — numba

Two ways are documented:
- the string `engine="numba"` with `raw=True`. It works today, but the docs warn that string values will stop being supported in a future version;
- a decorator such as `numba.jit`. This is the new style, and it needs the JIT library to support pandas' executor interface. **numba 0.68.1 doesn't yet**, so pandas rejects it.

It's worth it only on large numeric frames, and the first call includes compile time.

```python
df[["confidence", "tokens"]].apply(lambda a: a.max() - a.min(), raw=True, engine="numba", engine_kwargs={"nogil": True})
```

```
confidence      0.48
tokens        280.00
dtype: float64
```

```python
import numba
df[["confidence", "tokens"]].apply(lambda a: a.max() - a.min(), raw=True, engine=numba.jit)
```

```
ValueError: Unknown engine <function jit at 0x7fecdcbdab60>
```

## Gotchas

- `df.apply(f, axis=1)` on 1M rows takes seconds to minutes. Look for a vectorized form first.
- For grouped work use `groupby(...).agg/transform/apply`, not `apply` with manual filtering inside.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `func` | required | function (or list/dict of functions) applied to each column or row |
| `axis` | `0` | `0`/`'index'` = function gets each column · `1`/`'columns'` = each row |
| `raw` | `False` | pass NumPy arrays instead of Series (faster, no labels) |
| `result_type` | `None` | `axis=1` only: `'expand'`, `'reduce'`, `'broadcast'`, or `None` |
| `args` | `()` | tuple of positional arguments for `func` |
| `by_row` | `'compat'` | list/dict funcs: `'compat'` tries element-wise first · `False` passes whole Series |
| `engine` | `None` | `'numba'` (with `raw=True`; string form being phased out) or a JIT decorator (numba 0.68 rejected) |
| `engine_kwargs` | `None` | options for the numba engine |
| `**kwargs` | — | keyword arguments for `func` |
