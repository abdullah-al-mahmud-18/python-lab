# `DataFrameGroupBy.agg`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.api.typing.DataFrameGroupBy.agg.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Computes one or more summary values per group (and per column). `aggregate` is the same method under a longer name.

**Where you'll use it in the ladder:** The per-slice eval table: accuracy, n, mean confidence, p95 latency and cost per model or language (S5, S11, S17, S20, S25). It becomes the README table behind every "number" a stage exits with.

**Returns:** A `DataFrame` with one row per group (MultiIndex columns if you ask for several functions per column).

```python
DataFrameGroupBy.agg(func=None, *args, engine=None, engine_kwargs=None, **kwargs)
```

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

## 1. func — one function

```python
lab = df[df["gold"].notna()].assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows
```

```python
lab.groupby("model")[["confidence", "latency_ms"]].agg("mean").round(2)
```

```
       confidence  latency_ms
model                        
llm          0.75      732.67
tfidf        0.78       10.14
```

A NumPy function or your own function works too. It receives each group's column as a Series and must return **one** value:

```python
lab.groupby("model")["latency_ms"].agg(lambda s: s.quantile(0.95))
```

```
model
llm      844.0
tfidf     12.0
Name: latency_ms, dtype: float64
```

## 2. func — a list: several stats per column

```python
lab.groupby("model")["correct"].agg(["mean", "sum", "size"])
```

```
           mean  sum  size
model                     
llm    0.875000   14    16
tfidf  0.714286   10    14
```

On several columns you get MultiIndex columns `(column, function)`:

```python
lab.groupby("model")[["confidence", "tokens"]].agg(["mean", "max"]).round(2)
```

```
      confidence       tokens     
            mean   max   mean  max
model                             
llm         0.75  0.94  231.0  280
tfidf       0.78  0.96    0.0    0
```

## 3. func — a dict: different stats per column

```python
lab.groupby("model").agg({"correct": "mean", "latency_ms": ["median", "max"], "cost_usd": "sum"}).round(4)
```

```
      correct latency_ms        cost_usd
         mean     median    max      sum
model                                   
llm    0.8750      710.0  900.0   0.0074
tfidf  0.7143       10.0   12.0   0.0000
```

## 4. **kwargs — named aggregation (the one to remember)

`func=None` plus keyword arguments in the form `new_name=(column, function)` gives flat, readable column names. This is the form to use for eval tables:

```python
report = lab.groupby("model").agg(
    n=("correct", "size"),
    accuracy=("correct", "mean"),
    mean_conf=("confidence", "mean"),
    p95_latency_ms=("latency_ms", lambda s: s.quantile(0.95)),
    cost_usd=("cost_usd", "sum"),
).round(3)
report
```

```
        n  accuracy  mean_conf  p95_latency_ms  cost_usd
model                                                   
llm    16     0.875      0.749           844.0     0.007
tfidf  14     0.714      0.783            12.0     0.000
```

`pd.NamedAgg(column=..., aggfunc=...)` is the same thing, more verbose:

```python
lab.groupby("lang").agg(acc=pd.NamedAgg(column="correct", aggfunc="mean"))
```

```
               acc
lang              
banglish  0.727273
en        0.842105
```

When `func` is a callable, extra keyword arguments are passed on to it:

```python
def share_above(s, cut):
    return (s > cut).mean()
lab.groupby("model")["confidence"].agg(share_above, cut=0.8)
```

```
model
llm      0.437500
tfidf    0.642857
Name: confidence, dtype: float64
```

## 5. *args — positional arguments for func

```python
lab.groupby("model")["confidence"].agg(share_above, 0.9)
```

```
model
llm      0.125000
tfidf    0.285714
Name: confidence, dtype: float64
```

## 6. engine / engine_kwargs — numba JIT

For a **custom** function on millions of rows, `engine='numba'` compiles it. The function must accept `(values, index)` as NumPy arrays, and the first call is slow because it compiles. On 30 rows it isn't worth it; this just shows the mechanics:

```python
import numpy as np
def spread(values, index):
    return values.max() - values.min()
lab.groupby("model")[["confidence"]].agg(spread, engine="numba", engine_kwargs={"nogil": True, "parallel": False})
```

```
       confidence
model            
llm          0.43
tfidf        0.48
```

A normal Python function with `engine='numba'` fails, because the signature must be `(values, index)`:

```python
lab.groupby("model")[["confidence"]].agg(lambda s: s.max() - s.min(), engine="numba")
```

```
NumbaUtilError: The first 2 arguments to <lambda> must be ['values', 'index']
```

## 7. Related shortcuts

Common stats have their own methods, which are shorter and fast:

```python
lab.groupby("model")["correct"].mean()
```

```
model
llm      0.875000
tfidf    0.714286
Name: correct, dtype: float64
```

```python
lab.groupby("model")["confidence"].describe().round(2)
```

```
       count  mean   std   min   25%   50%   75%   max
model                                                 
llm     16.0  0.75  0.13  0.51  0.65  0.78  0.83  0.94
tfidf   14.0  0.78  0.17  0.48  0.62  0.86  0.90  0.96
```

`agg` keeps one row per group. To put a group statistic back on **every row**, use `transform` (file 34).

## Gotchas

- A function passed to `agg` must reduce a group to a single value; returning a Series raises an error or gives strange output.
- Lambdas in a list all get the column name `<lambda>`. Use named aggregation to name them.
- `size` counts rows (NaN included); `count` counts non-null values.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `func` | `None` | function, string name, list of them, dict `{col: func(s)}`, or `None` for named aggregation |
| `*args` | — | positional arguments passed to `func` |
| `engine` | `None` | `'cython'` (default) or `'numba'` (JIT-compiled user functions) |
| `engine_kwargs` | `None` | numba options: `{'nogil': …, 'parallel': …}` |
| `**kwargs` | — | named aggregation `out_name=(column, func)`, or keyword arguments for `func` |
