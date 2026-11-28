# `Series.map`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.Series.map.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Transforms each value of a Series using a dict, another Series, or a function: element by element.

**Where you'll use it in the ladder:** Label normalization and remapping (`'bill' → 'billing'`), mapping labels to IDs for training (S22, S23), and Banglish spelling normalization tables (S37).

**Returns:** A `Series` of the same length and index.

```python
Series.map(func=None, na_action=None, engine=None, **kwargs)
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

## 1. func — a dict (lookup table)

Values missing from the dict become **NaN**, so check for them:

```python
label2id = {"account": 0, "billing": 1, "delivery": 2, "technical": 3}
df["gold"].map(label2id).head(5)
```

```
0    1.0
1    2.0
2    0.0
3    3.0
4    1.0
Name: gold, dtype: float64
```

```python
df["pred"].map({"billing": "Finance", "delivery": "Logistics"}).value_counts(dropna=False)
```

```
pred
NaN          14
Finance      11
Logistics     7
Name: count, dtype: int64
```

To keep unmapped values instead of NaN, use `Series.replace` or `.map(d).fillna(original)`:

```python
df["pred"].replace({"billing": "Finance"}).unique()
```

```
<ArrowStringArray>
['Finance', 'delivery', 'account', 'technical']
Length: 4, dtype: str
```

## 2. func — a Series (lookup by index)

A Series works like a dict: its index is the key. Here the lookup comes from the `teams` table:

```python
sla = teams.set_index("label")["sla_hours"]
df.assign(sla=df["pred"].map(sla))[["ticket_id", "pred", "sla"]].head(5)
```

```
  ticket_id       pred   sla
0      T001    billing  24.0
1      T002   delivery  48.0
2      T003    account  12.0
3      T004  technical   NaN
4      T005    billing  24.0
```

## 3. func — a function

```python
df["text"].map(len).head(3)
```

```
0    34
1    27
2    34
Name: text, dtype: int64
```

```python
df["text"].map(lambda t: t.lower().split()[0]).head(3)
```

```
0      refund
1        amar
2    password
Name: text, dtype: str
```

For string work, `.str` methods (`df['text'].str.len()`) are usually faster and handle NaN for you.

## 4. na_action — skip NaN

Without it, your function receives NaN and may crash:

```python
df["gold"].map(lambda s: s.upper()).head(3)
```

```
AttributeError: 'float' object has no attribute 'upper'
```

```python
df["gold"].map(lambda s: s.upper(), na_action="ignore").iloc[[0, 26, 31]]
```

```
0     BILLING
26        NaN
31        NaN
Name: gold, dtype: str
```

## 5. **kwargs — extra arguments for the function

```python
def bucket(conf, cut):
    return "high" if conf >= cut else "low"
df["confidence"].map(bucket, cut=0.75).value_counts()
```

```
confidence
high    18
low     14
Name: count, dtype: int64
```

## 6. engine — JIT-compile the function

`engine` is new in pandas 3.x. You pass a JIT **decorator** (the docs name `numba.jit`/`numba.njit`, `bodo.jit`, `blosc2.jit`), and pandas hands your function to that library to compile. It works only if the library implements pandas' new executor interface. With **numba 0.68.1** (installed here) pandas rejects the decorator:

```python
import numba
df["latency_ms"].fillna(0).map(lambda x: x / 1000.0, engine=numba.njit).head(3)
```

```
ValueError: Not a valid engine: <function njit at 0x7fecdc67f4c0>
```

So for now, leave `engine` unset. For speed, use vectorized arithmetic instead, which is faster than any per-element function: `df['latency_ms'] / 1000`. It also never works with a dict or Series mapping:

```python
df["pred"].map({"billing": 1}, engine=numba.njit)
```

```
ValueError: The engine argument can only be specified when func is a function
```

## Gotchas

- A dict lookup turns unknown keys into NaN silently. After mapping labels to IDs, assert `ids.notna().all()`.
- `Series.map` is element-wise. `DataFrame.map` (formerly `applymap`) is the element-wise version for whole frames.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `func` | `None` | dict, Series (lookup), or a function applied to each value |
| `na_action` | `None` | `'ignore'` = don't call the function on NaN, keep NaN |
| `engine` | `None` | JIT decorator for `func` (needs a library supporting pandas' executor API; numba 0.68 is rejected) |
| `**kwargs` | — | extra keyword arguments passed to the function |
