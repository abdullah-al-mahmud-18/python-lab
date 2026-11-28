# `DataFrame.where`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.where.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Keeps values where a condition is `True` and replaces the rest (with NaN by default). `mask` is the mirror: it replaces where the condition is `True`.

**Where you'll use it in the ladder:** Capping or blanking values: hide predictions under the abstention threshold (S5 "confidence + abstention"), clamp latency outliers for plots, and mask cells in reports.

**Returns:** A new object of the same shape.

```python
DataFrame.where(cond, other=<no_default>, *, inplace=False, axis=None, level=None)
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

## 1. cond — keep where True

Abstention: keep the prediction only when confidence ≥ 0.6; otherwise NaN means "no answer, send to a human":

```python
answered = df["pred"].where(df["confidence"] >= 0.6)
answered.isna().sum(), answered.head(7).tolist()
```

```
(np.int64(6), ['billing', 'delivery', 'account', 'technical', 'billing', nan, 'account'])
```

A callable condition fits method chains:

```python
df["latency_ms"].where(lambda s: s < 800).isna().sum()
```

```
4
```

## 2. other — replacement values

```python
df["pred"].where(df["confidence"] >= 0.6, other="HUMAN_REVIEW").value_counts().head(3)
```

```
pred
billing     9
account     7
delivery    6
Name: count, dtype: int64
```

`other` can be another Series, which gives an element-wise choice. Clamp latency at 800 ms for a plot:

```python
df["latency_ms"].where(df["latency_ms"] <= 800, 800).max()
```

```
800.0
```

`mask` is the inverse, often easier to read:

```python
df["latency_ms"].mask(df["latency_ms"] > 800, 800).max()
```

```
800.0
```

For plain clamping, `clip` is the simplest: `df['latency_ms'].clip(upper=800)`.

## 3. Coverage vs accuracy — the abstention trade-off

Raising the threshold answers fewer tickets more accurately. That's the S3 cascade threshold choice:

```python
lab = df.dropna(subset=["gold"])
rows = []
for thr in [0.0, 0.6, 0.7, 0.8]:
    a = lab["pred"].where(lab["confidence"] >= thr)
    kept = a.notna()
    rows.append({"threshold": thr, "coverage": kept.mean(), "accuracy_on_answered": (a[kept] == lab["gold"][kept]).mean()})
pd.DataFrame(rows).round(3)
```

```
   threshold  coverage  accuracy_on_answered
0        0.0     1.000                   0.8
1        0.6     0.800                   1.0
2        0.7     0.667                   1.0
3        0.8     0.533                   1.0
```

## 4. axis / level — aligning a Series `other`

When `other` is a Series and the frame has several columns, `axis` says how the Series lines up. `axis=1` matches the Series index to the **columns**, so each column's missing cells get that column's median:

```python
num = df[["latency_ms", "confidence"]].iloc[20:24]
num.where(num.notna(), num.median(), axis=1)
```

```
    latency_ms  confidence
20       730.0        0.69
21        10.0        0.89
22       730.0        0.66
23       770.0        0.72
```

`level` does the same alignment for one level of a MultiIndex; it's rarely needed.

```python
mi = df.set_index(["model", "ticket_id"])[["confidence"]].head(3)
mi.where(mi > 0.8, pd.Series({"tfidf": 0.0, "llm": -1.0}), axis=0, level="model")
```

```
                 confidence
model ticket_id            
tfidf T001             0.92
llm   T002             0.81
      T003            -1.00
```

## 5. inplace — supported

```python
d = df[["confidence"]].copy()
d.where(d >= 0.6, 0.0, inplace=True)
(d["confidence"] == 0).sum()
```

```
6
```

## Gotchas

- `where` keeps where `True`, which is the opposite of SQL `CASE WHEN cond THEN replace`. If that reads backwards, use `mask`.
- `np.where(cond, a, b)` returns a plain array (no index), handy inside `assign`.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `cond` | required | boolean Series/DataFrame/array, or a callable returning one |
| `other` | `<no_default>` | replacement where `cond` is `False` (scalar, Series, DataFrame, or callable) |
| `inplace` | `False` | modify in place (still supported for `where`) |
| `axis` | `None` | alignment axis when `other` is a Series |
| `level` | `None` | alignment level for MultiIndex |
