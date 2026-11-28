# `DataFrame.sample`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.sample.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Returns random rows (or columns), with or without replacement.

**Where you'll use it in the ladder:** Shuffling before a split (S1, S22), drawing hand-check samples ("20 random removed docs per filter", S32), and **bootstrap confidence intervals** (S5: resample with replacement, recompute the metric).

**Returns:** A `DataFrame` with the sampled rows (original labels kept).

```python
DataFrame.sample(
    n=None,
    frac=None,
    replace=False,
    weights=None,
    random_state=None,
    axis=None,
    ignore_index=False,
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

## 1. n / frac — how many

```python
df.sample(n=3, random_state=0)[["ticket_id", "gold", "pred"]]
```

```
   ticket_id       gold       pred
11      T011    billing  technical
22      T021  technical  technical
10      T010   delivery   delivery
```

```python
len(df.sample(frac=0.25, random_state=0))
```

```
8
```

`frac=1` is a full shuffle, the first step of a random split:

```python
df.sample(frac=1, random_state=0)["ticket_id"].head(5).tolist()
```

```
['T011', 'T021', 'T010', 'T003', 'T015']
```

```python
df.sample(n=3, frac=0.5)
```

```
ValueError: Please enter a value for `frac` OR `n`, not both
```

## 2. random_state — reproducibility

Same seed, same rows. Every sample in an experiment should be seeded so results can be reproduced:

```python
df.sample(3, random_state=7).index.tolist(), df.sample(3, random_state=7).index.tolist()
```

```
([2, 26, 1], [2, 26, 1])
```

A NumPy `Generator` works too, and it advances between calls:

```python
rng = np.random.default_rng(42)
df.sample(3, random_state=rng).index.tolist(), df.sample(3, random_state=rng).index.tolist()
```

```
([20, 2, 23], [2, 22, 25])
```

## 3. replace — bootstrap confidence intervals

With replacement, a row can be picked several times. Resample the labelled set 2,000 times with replacement, recompute accuracy each time, and take the 2.5th/97.5th percentiles. That's a 95% bootstrap CI, the core of S5:

```python
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d.gold == d.pred)
rng = np.random.default_rng(0)
boot = [lab.sample(frac=1, replace=True, random_state=rng)["correct"].mean() for _ in range(2000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"accuracy {lab.correct.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]  (n={len(lab)})")
```

```
accuracy 0.800  95% CI [0.633, 0.933]  (n=30)
```

With only 30 labelled items the interval is wide, roughly ±0.15. That's why S5 asks for a 200-item golden set.

```python
len(df.sample(frac=2, random_state=0))
```

```
ValueError: Replace has to be set to `True` when upsampling the population `frac` > 1.
```

## 4. weights — non-uniform sampling

Oversample low-confidence predictions for human review. Rows under 0.7 confidence get 10× the weight:

```python
w = np.where(df["confidence"] < 0.7, 10, 1)
picked = df.sample(n=8, weights=w, random_state=0)
print("share < 0.7 in sample:", (picked["confidence"] < 0.7).mean(), " in data:", round((df["confidence"] < 0.7).mean(), 3))
```

```
share < 0.7 in sample: 1.0  in data: 0.344
```

Remember the sample is now biased on purpose. Metrics computed on it must be re-weighted, or they overstate the error rate.

A column name works too:

```python
df.assign(w=1 - df["confidence"]).sample(n=2, weights="w", random_state=0)[["ticket_id", "confidence"]]
```

```
   ticket_id  confidence
19      T018        0.74
24      T023        0.84
```

## 5. Stratified samples — per group

`groupby(...).sample(...)` draws the same number from every group, which is useful for a balanced review set:

```python
df.groupby("lang").sample(n=2, random_state=0)[["ticket_id", "lang"]]
```

```
   ticket_id      lang
11      T011  banglish
27      T026  banglish
17      T016        en
29      T028        en
```

## 6. axis — sample columns

```python
df.sample(n=3, axis=1, random_state=0).columns.tolist()
```

```
['pred', 'cost_usd', 'text']
```

## 7. ignore_index — renumber

```python
df.sample(3, random_state=0, ignore_index=True)[["ticket_id"]]
```

```
  ticket_id
0      T011
1      T021
2      T010
```

## Gotchas

- Without `random_state`, every run gives different rows and your numbers can't be reproduced.
- For train/test splits on data with repeated IDs (T007, T015), sample **IDs** and then select rows, or the same ticket lands on both sides.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `n` | `None` | number of items to draw (can't combine with `frac`) |
| `frac` | `None` | fraction of items to draw (`1` = shuffle everything; `>1` needs `replace=True`) |
| `replace` | `False` | sample with replacement (the same row can appear several times) |
| `weights` | `None` | column name or array: probability weight per row |
| `random_state` | `None` | seed (int) or `np.random.Generator` for reproducible draws |
| `axis` | `None` | `0` sample rows (default) · `1` sample columns |
| `ignore_index` | `False` | renumber the result 0…n−1 |
