# `pandas.qcut`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.qcut.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Puts values into bins with (roughly) **equal numbers of rows**, using quantiles. Quartiles, deciles and so on.

**Where you'll use it in the ladder:** Equal-mass calibration bins (S5), latency/length quartiles for slicing metrics ("is accuracy worse on long tickets?"), and cost deciles per tenant (S20).

**Returns:** A Categorical Series (or array); with `retbins=True`, also the edges.

```python
pandas.qcut(x, q, labels=None, retbins=False, precision=3, duplicates='raise')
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

## 1. x / q — equal-count bins

```python
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows
```

```python
pd.qcut(lab["confidence"], q=4).value_counts(sort=False)
```

```
confidence
(0.479, 0.63]     8
(0.63, 0.815]     7
(0.815, 0.888]    7
(0.888, 0.96]     8
Name: count, dtype: int64
```

Compare with `cut(bins=4)`, which gives equal widths and very unequal counts:

```python
pd.cut(lab["confidence"], bins=4).value_counts(sort=False)
```

```
confidence
(0.48, 0.6]      7
(0.6, 0.72]      4
(0.72, 0.84]     8
(0.84, 0.96]    11
Name: count, dtype: int64
```

Custom quantiles: bottom half, next 40%, top 10%:

```python
pd.qcut(lab["confidence"], q=[0, 0.5, 0.9, 1.0]).value_counts(sort=False)
```

```
confidence
(0.479, 0.815]    15
(0.815, 0.931]    12
(0.931, 0.96]      3
Name: count, dtype: int64
```

## 2. labels — named quantiles

Is accuracy worse on long tickets? Split by text-length quartiles:

```python
lab["len_q"] = pd.qcut(lab["text"].str.len(), q=4, labels=["Q1 short", "Q2", "Q3", "Q4 long"])
lab.groupby("len_q", observed=True)["correct"].agg(["mean", "size"]).round(2)
```

```
          mean  size
len_q               
Q1 short  0.91    11
Q2        0.50     4
Q3        0.86     7
Q4 long   0.75     8
```

```python
pd.qcut(lab["confidence"], q=4, labels=False).head(5).tolist()
```

```
[3, 1, 1, 2, 3]
```

## 3. retbins / precision — the edges

```python
cats, edges = pd.qcut(lab["confidence"], q=4, retbins=True)
edges
```

```
[0.48   0.63   0.815  0.8875 0.96  ]
```

```python
pd.qcut(lab["confidence"], q=4, precision=1).cat.categories.tolist()
```

```
[Interval(0.4, 0.6, closed='right'), Interval(0.6, 0.8, closed='right'), Interval(0.8, 0.9, closed='right'), Interval(0.9, 1.0, closed='right')]
```

## 4. duplicates — many tied values

`tokens` is 0 for every tfidf row, so several quantile edges are all 0, and that raises:

```python
pd.qcut(df["tokens"], q=4)
```

```
ValueError: Bin edges must be unique: Index([0.0, 0.0, 197.5, 228.5, 280.0], dtype='float64', name='tokens').
```

```python
pd.qcut(df["tokens"], q=4, duplicates="drop").value_counts(sort=False)
```

```
tokens
(-0.001, 197.5]    16
(197.5, 228.5]      8
(228.5, 280.0]      8
Name: count, dtype: int64
```

With `'drop'` you get fewer bins than you asked for. Check before reporting "quartiles".

## Gotchas

- Equal counts ≠ equal widths: a qcut bin can be very wide or very narrow.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `x` | required | 1-D numeric array or Series |
| `q` | required | number of quantiles (4 = quartiles) or a list of quantiles like `[0, .5, .9, 1]` |
| `labels` | `None` | names for the bins, or `False` for integer codes |
| `retbins` | `False` | also return the bin edges |
| `precision` | `3` | decimal places used in the bin labels |
| `duplicates` | `'raise'` | `'raise'` or `'drop'` when quantile edges repeat (many tied values) |
