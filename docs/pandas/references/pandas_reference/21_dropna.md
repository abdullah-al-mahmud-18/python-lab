# `DataFrame.dropna`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.dropna.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Removes rows (or columns) that contain missing values.

**Where you'll use it in the ladder:** Keeping only labelled rows before computing metrics (S5), and dropping failed runs (timeouts with no latency) before latency stats (S20, S25).

**Returns:** A new `DataFrame` (or `None` with the deprecated `inplace=True`).

```python
DataFrame.dropna(
    *,
    axis=0,
    how=<no_default>,
    thresh=<no_default>,
    subset=None,
    inplace=<no_default>,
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

## 1. Default — drop any row with any NaN

Too aggressive here: it drops rows that are missing only `tags`, which is irrelevant for metrics:

```python
len(df), len(df.dropna())
```

```
(32, 26)
```

## 2. subset — only the columns that matter

For accuracy you need `gold`; for latency stats you need `latency_ms`. Drop by the column the metric needs:

```python
labelled = df.dropna(subset=["gold"])
print(len(labelled), (labelled["gold"] == labelled["pred"]).mean().round(3))
```

```
30 0.8
```

```python
df.dropna(subset=["latency_ms"]).groupby("model")["latency_ms"].median()
```

```
model
llm      705.0
tfidf     10.0
Name: latency_ms, dtype: float64
```

## 3. how — any vs all

```python
m = df[["gold", "latency_ms", "tags"]]
print(len(m.dropna(how="any")), len(m.dropna(how="all")))
```

```
26 32
```

No row is missing **all three**, so `how='all'` keeps all 32. Combined with `subset`, it means "drop only if all of these are missing":

```python
len(df.dropna(subset=["gold", "tags"], how="all"))
```

```
31
```

## 4. thresh — at least n present

Keep rows with at least 12 of the 13 columns filled, i.e. at most one missing value:

```python
len(df.dropna(thresh=12)), len(df.dropna(thresh=13))
```

```
(31, 26)
```

`thresh` and `how` can't be combined:

```python
df.dropna(thresh=12, how="any")
```

```
TypeError: You cannot set both the how and thresh arguments at the same time.
```

## 5. axis — drop columns instead

Drop every column that has any missing value:

```python
df.dropna(axis=1).columns.tolist()
```

```
['ticket_id', 'created_at', 'channel', 'lang', 'text', 'pred', 'confidence', 'model', 'tokens', 'cost_usd']
```

With `axis=1`, `subset` names **rows** (index labels) to check:

```python
"latency_ms" in df.dropna(axis=1, subset=[0]).columns, "latency_ms" in df.dropna(axis=1, subset=[22]).columns
```

```
(True, False)
```

Row 22 (T021) has a missing `latency_ms`, so checking only that row drops the `latency_ms` column; row 0 has no gaps, so checking it drops nothing.

## 6. ignore_index — renumber

```python
df.dropna(subset=["gold"], ignore_index=True).index[-3:].tolist()
```

```
[27, 28, 29]
```

## 7. inplace — deprecated

```python
d = df.copy()
d.dropna(subset=["gold"], inplace=True)
len(d)
```

```
30
Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
```

## Gotchas

- Report how many rows you dropped and why. "Accuracy on 30 of 32 tickets (2 unlabelled)" is honest; silently dividing by 30 is not.
- `isna().sum()` before `dropna` tells you what you're about to lose.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `axis` | `0` | `0`/`'index'` drop rows · `1`/`'columns'` drop columns |
| `how` | `<no_default>` | `'any'` (default: drop if any NaN) or `'all'` (drop only if all NaN) |
| `thresh` | `<no_default>` | keep rows with **at least** this many non-NaN values |
| `subset` | `None` | only look at these columns (or rows, with `axis=1`) |
| `inplace` | `<no_default>` | **deprecated in 3.1** — reassign instead |
| `ignore_index` | `False` | renumber the result 0…n−1 |
