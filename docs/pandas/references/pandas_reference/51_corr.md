# `DataFrame.corr`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Pairwise correlation between numeric columns: Pearson (linear), Spearman (rank) or Kendall (rank-pair).

**Where you'll use it in the ladder:** Does confidence relate to correctness? Do judge scores track human scores (S11)? Is latency driven by tokens (S25 cost model)? Correlation is a quick first check before a proper test.

**Returns:** A square correlation `DataFrame`.

```python
DataFrame.corr(method='pearson', min_periods=1, numeric_only=False)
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

## 1. method — pearson, spearman, kendall

```python
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows
```

```python
llm = lab[lab["model"] == "llm"].assign(correct=lambda d: d["correct"].astype(int))
llm[["confidence", "correct", "latency_ms", "tokens"]].corr().round(2)
```

```
            confidence  correct  latency_ms  tokens
confidence        1.00     0.63       -0.62   -0.44
correct           0.63     1.00       -0.71   -0.64
latency_ms       -0.62    -0.71        1.00    0.99
tokens           -0.44    -0.64        0.99    1.00
```

`tokens` ↔ `latency_ms` is strongly positive: longer generations take longer, which is the basis of the S25 cost model. Rank methods are robust to outliers and only assume a monotonic relationship:

```python
llm[["confidence", "correct", "latency_ms", "tokens"]].corr(method="spearman").round(2)
```

```
            confidence  correct  latency_ms  tokens
confidence        1.00     0.57       -0.56   -0.43
correct           0.57     1.00       -0.55   -0.53
latency_ms       -0.56    -0.55        1.00    1.00
tokens           -0.43    -0.53        1.00    1.00
```

```python
llm[["tokens", "latency_ms"]].corr(method="kendall").round(2)
```

```
            tokens  latency_ms
tokens        1.00        0.98
latency_ms    0.98        1.00
```

A callable defines your own measure, e.g. cosine similarity between two score vectors:

```python
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
llm[["confidence", "tokens"]].corr(method=cosine).round(3)
```

```
            confidence  tokens
confidence       1.000   0.975
tokens           0.975   1.000
```

## 2. numeric_only — text columns

```python
df.corr()
```

```
ValueError: could not convert string to float: 'T001'
```

```python
df.corr(numeric_only=True).round(2).loc[["confidence"]]
```

```
            confidence  latency_ms  tokens  cost_usd
confidence         1.0       -0.12   -0.13     -0.13
```

## 3. min_periods — too few pairs

Correlation on a handful of points is noise. `min_periods` returns NaN when there are too few non-missing pairs:

```python
small = llm[["confidence", "latency_ms"]].head(4)
small.corr().round(2).iloc[0, 1], small.corr(min_periods=5).iloc[0, 1]
```

```
(np.float64(-0.32), np.float64(nan))
```

## 4. Series.corr — one pair

```python
llm["tokens"].corr(llm["latency_ms"]).round(3)
```

```
0.992
```

Correlation is not significance. With n = 16 llm rows, test it (e.g. `scipy.stats.pearsonr`) or bootstrap a CI (file 31) before you write the number in a README.

```python
from scipy import stats
r, p = stats.pearsonr(llm.dropna(subset=["latency_ms"])["tokens"], llm.dropna(subset=["latency_ms"])["latency_ms"])
f"r = {r:.3f}, p = {p:.1e}"
```

```
r = 0.992, p = 4.0e-13
```

## Gotchas

- Pearson measures **linear** association only; always look at a scatter plot too.
- Correlation with a 0/1 column (`correct`) is the point-biserial correlation. It's fine as a first look; AUROC is the better metric for "does confidence separate right from wrong".

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `method` | `'pearson'` | `'pearson'` (default), `'spearman'`, `'kendall'`, or a callable `f(a, b) → float` |
| `min_periods` | `1` | minimum non-NaN pairs needed for a result (else NaN) |
| `numeric_only` | `False` | only use numeric columns (otherwise text columns raise) |
