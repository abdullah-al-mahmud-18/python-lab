# `pandas.cut`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.cut.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Puts numeric values into bins **you choose** (fixed edges or equal-width bins), returning which bin each value falls in.

**Where you'll use it in the ladder:** **Calibration** (S5: B2 Calibration): bucket predictions by confidence and compare each bucket's accuracy with its mean confidence. Also latency bands for SLOs (S21) and length buckets for chunk-size studies (S10).

**Returns:** A Categorical Series (or array) of bins; with `retbins=True`, also the bin edges.

```python
pandas.cut(
    x,
    bins,
    right=True,
    labels=None,
    retbins=False,
    precision=3,
    include_lowest=False,
    duplicates='raise',
    ordered=True,
)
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

## 1. x / bins — explicit edges

```python
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows
```

```python
pd.cut(lab["confidence"], bins=[0, 0.6, 0.8, 1.0]).value_counts(sort=False)
```

```
confidence
(0.0, 0.6]     7
(0.6, 0.8]     7
(0.8, 1.0]    16
Name: count, dtype: int64
```

The calibration table: in each confidence bucket, is accuracy close to the average confidence?

```python
lab["bucket"] = pd.cut(lab["confidence"], bins=[0, 0.6, 0.7, 0.8, 0.9, 1.0])
cal = lab.groupby("bucket", observed=True).agg(n=("correct", "size"), mean_conf=("confidence", "mean"), accuracy=("correct", "mean")).round(3)
cal
```

```
             n  mean_conf  accuracy
bucket                             
(0.0, 0.6]   7      0.546     0.143
(0.6, 0.7]   3      0.657     1.000
(0.7, 0.8]   4      0.755     1.000
(0.8, 0.9]  10      0.853     1.000
(0.9, 1.0]   6      0.935     1.000
```

This toy model is **over-confident below 0.6** (55% confidence, 14% accuracy) and **under-confident above it** (every prediction above 0.6 is right). With only 3–10 items per bucket, treat it as an illustration; S5 needs a bigger golden set and CIs per bucket.

Expected Calibration Error (ECE) = the size-weighted gap between accuracy and confidence:

```python
round(float((cal["n"] / cal["n"].sum() * (cal["accuracy"] - cal["mean_conf"]).abs()).sum()), 3)
```

```
0.223
```

An int `bins` gives equal-width bins between the min and the max (the range is widened by 0.1% so the min is included):

```python
pd.cut(lab["confidence"], bins=3).value_counts(sort=False)
```

```
confidence
(0.48, 0.64]     8
(0.64, 0.8]      6
(0.8, 0.96]     16
Name: count, dtype: int64
```

An `IntervalIndex` defines exact bins. Values outside every bin become NaN:

```python
pd.cut(pd.Series([0.3, 0.75, 0.95]), bins=pd.IntervalIndex.from_tuples([(0.5, 0.8), (0.8, 1.0)])).tolist()
```

```
[nan, Interval(0.5, 0.8, closed='right'), Interval(0.8, 1.0, closed='right')]
```

## 2. labels — readable names or integer codes

```python
pd.cut(lab["confidence"], bins=[0, 0.6, 0.8, 1.0], labels=["low", "mid", "high"]).value_counts(sort=False)
```

```
confidence
low      7
mid      7
high    16
Name: count, dtype: int64
```

`labels=False` returns the bin number. That's useful as a model feature or an array index:

```python
pd.cut(lab["confidence"], bins=[0, 0.6, 0.8, 1.0], labels=False).head(5).tolist()
```

```
[2, 2, 1, 2, 2]
```

## 3. right / include_lowest — edge handling

Is 0.6 in the first or the second bucket? It depends on `right`:

```python
v = pd.Series([0.6, 0.8])
pd.cut(v, [0, 0.6, 0.8, 1.0]).tolist(), pd.cut(v, [0, 0.6, 0.8, 1.0], right=False).tolist()
```

```
([Interval(0.0, 0.6, closed='right'), Interval(0.6, 0.8, closed='right')], [Interval(0.6, 0.8, closed='left'), Interval(0.8, 1.0, closed='left')])
```

With right-closed bins, a value exactly at the lowest edge falls outside, unless `include_lowest=True`:

```python
pd.cut(pd.Series([0.0, 0.5]), [0, 0.6, 1.0]).tolist(), pd.cut(pd.Series([0.0, 0.5]), [0, 0.6, 1.0], include_lowest=True).tolist()
```

```
([nan, Interval(0.0, 0.6, closed='right')], [Interval(-0.001, 0.6, closed='right'), Interval(-0.001, 0.6, closed='right')])
```

## 4. retbins / precision — edges and label formatting

```python
cats, edges = pd.cut(lab["latency_ms"].dropna(), bins=4, retbins=True)
edges.round(1)
```

```
[  7.1 231.  454.  677.  900. ]
```

```python
pd.cut(lab["confidence"], bins=3, precision=1).cat.categories.tolist()
```

```
[Interval(0.5, 0.6, closed='right'), Interval(0.6, 0.8, closed='right'), Interval(0.8, 1.0, closed='right')]
```

## 5. duplicates — repeated edges

```python
pd.cut(lab["confidence"], bins=[0, 0.5, 0.5, 1.0])
```

```
ValueError: Bin edges must be unique: Index([0.0, 0.5, 0.5, 1.0], dtype='float64').
```

```python
pd.cut(lab["confidence"], bins=[0, 0.5, 0.5, 1.0], duplicates="drop").cat.categories.tolist()
```

```
[Interval(0.0, 0.5, closed='right'), Interval(0.5, 1.0, closed='right')]
```

## 6. ordered — ordered categories

By default the result is an **ordered** categorical, so comparisons work. `ordered=False` (only allowed with `labels`) makes it unordered, and repeated labels are then allowed:

```python
b = pd.cut(lab["confidence"], bins=[0, 0.6, 0.8, 1.0], labels=["low", "mid", "high"])
(b > "low").sum()
```

```
23
```

```python
pd.cut(lab["confidence"], bins=[0, 0.6, 0.8, 1.0], labels=["review", "auto", "auto"], ordered=False).value_counts()
```

```
confidence
auto      23
review     7
Name: count, dtype: int64
```

## Gotchas

- `cut` = bins of equal **width** or your own edges; `qcut` = bins with equal **counts** (file 46).
- Group by a `cut` result with `observed=True` (the default) to skip empty buckets.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `x` | required | 1-D numeric array or Series |
| `bins` | required | int (equal-width bins), list of edges, or an `IntervalIndex` |
| `right` | `True` | bins include their right edge `(a, b]` (default) or left edge `[a, b)` |
| `labels` | `None` | names for the bins, or `False` to return integer bin codes |
| `retbins` | `False` | also return the bin edges |
| `precision` | `3` | decimal places used in the bin labels |
| `include_lowest` | `False` | make the first bin include its left edge |
| `duplicates` | `'raise'` | `'raise'` or `'drop'` when edges repeat |
| `ordered` | `True` | whether the resulting categorical is ordered |
