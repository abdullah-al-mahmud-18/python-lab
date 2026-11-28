# `DataFrame.transform`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.transform.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Applies a function and returns a result with **the same shape** as the input. Combined with `groupby`, it puts a group statistic on every row.

**Where you'll use it in the ladder:** Per-group normalization (z-score of latency within each model), "difference from the model's average", and the group-aware `fillna` used in benchmarks (S20, S25).

**Returns:** A `DataFrame` of the same length (it raises `ValueError` if the function changes the length).

```python
DataFrame.transform(func, axis=0, *args, **kwargs)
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
num = df[["confidence", "latency_ms", "tokens"]]
num.transform(lambda s: (s - s.mean()) / s.std()).round(2).head(4)
```

```
   confidence  latency_ms  tokens
0        1.09       -1.00   -1.04
1        0.35        0.70    0.74
2        0.07        0.89    0.91
3        0.82       -1.01   -1.04
```

A string calls the method of that name:

```python
num.transform("rank").head(3)
```

```
   confidence  latency_ms  tokens
0        28.0        14.0     8.0
1        17.0        16.0    18.0
2        15.0        24.0    25.0
```

A list applies several functions, giving MultiIndex columns:

```python
df[["confidence"]].transform(["rank", lambda s: s - s.mean()]).round(3).head(3)
```

```
  confidence         
        rank <lambda>
0       28.0    0.161
1       17.0    0.051
2       15.0    0.011
```

A dict applies a different function per column (other columns are dropped):

```python
num.transform({"confidence": "rank", "tokens": "cumsum"}).head(3)
```

```
   confidence  tokens
0        28.0       0
1        17.0     210
2        15.0     440
```

## 2. Shape rule — no aggregation

A reducing function (one value per column) is rejected:

```python
num.transform("mean")
```

```
ValueError: Function did not transform
```

## 3. axis — per row

Each row is divided by its own maximum:

```python
df[["confidence", "cost_usd"]].assign(cost_usd=df["cost_usd"] * 1000).transform(lambda r: r / r.max(), axis=1).head(3).round(3)
```

```
   confidence  cost_usd
0         1.0     0.000
1         1.0     0.519
2         1.0     0.597
```

## 4. *args / **kwargs — extra arguments

Positional arguments come **after** `axis`. Passing one positionally without `axis` makes pandas read it as the axis:

```python
def clip_scale(s, lo, hi=1.0):
    return s.clip(lo, hi) / hi
df[["confidence"]].transform(clip_scale, 0, 0.6).head(3)
```

```
   confidence
0        0.92
1        0.81
2        0.77
```

```python
df[["confidence"]].transform(clip_scale, 0.6)
```

```
ValueError: No axis named 0.6 for object type DataFrame
```

```python
df[["confidence"]].transform(clip_scale, lo=0.6, hi=0.9).round(3).head(3)
```

```
   confidence
0       1.000
1       0.900
2       0.856
```

## 5. groupby + transform — the everyday use

A group statistic broadcast back to every row: each request's latency compared with its model's median. That's how you find outliers *within* a model:

```python
med = df.groupby("model")["latency_ms"].transform("median")
out = df.assign(model_median=med, ratio=(df["latency_ms"] / med).round(2))
out.sort_values("ratio", ascending=False)[["ticket_id", "model", "latency_ms", "model_median", "ratio"]].head(4)
```

```
   ticket_id  model  latency_ms  model_median  ratio
14      T014    llm       900.0         705.0   1.28
11      T011  tfidf        12.0          10.0   1.20
0       T001  tfidf        12.0          10.0   1.20
29      T028  tfidf        12.0          10.0   1.20
```

Share of each model's total cost per request:

```python
df.assign(cost_share=df["cost_usd"] / df.groupby("model")["cost_usd"].transform("sum")).query("model == 'llm'")["cost_share"].sum().round(6)
```

```
1.0
```

`transform` vs `agg`: `agg` returns one row per group (2 rows), `transform` returns one value per original row (32):

```python
len(df.groupby("model")["latency_ms"].agg("median")), len(df.groupby("model")["latency_ms"].transform("median"))
```

```
(2, 32)
```

## Gotchas

- Rows whose group key is NaN get NaN from `groupby(...).transform` (with the default `dropna=True`).
- Don't mutate the input inside `func`; return a new object.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `func` | required | function, string name, list of them, or `{column: func}` |
| `axis` | `0` | `0` apply to each column (default) · `1` apply to each row |
| `*args` | — | positional arguments for `func` (they come **after** `axis`) |
| `**kwargs` | — | keyword arguments for `func` |
