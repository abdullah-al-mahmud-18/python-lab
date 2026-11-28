# `DataFrame.drop`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.drop.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Removes rows or columns by **label**.

**Where you'll use it in the ladder:** Dropping helper columns before saving (`correct`, `needs_review`), removing PII columns before sharing data (S12, S34), and dropping known-bad rows by ID.

**Returns:** A new `DataFrame` (or `None` with the deprecated `inplace=True`).

```python
DataFrame.drop(
    labels=None,
    *,
    axis=0,
    index=None,
    columns=None,
    level=None,
    inplace=<no_default>,
    errors='raise',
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

## 1. columns — remove columns

Strip PII-like and internal columns before sharing a dataset:

```python
df.drop(columns=["text", "created_at", "tags"]).columns.tolist()
```

```
['ticket_id', 'channel', 'lang', 'gold', 'pred', 'confidence', 'model', 'latency_ms', 'tokens', 'cost_usd']
```

## 2. index — remove rows by label

Remove the second T007 (row label 7) after a manual check:

```python
len(df.drop(index=[7])), df.drop(index=[7])["ticket_id"].duplicated().sum()
```

```
(31, np.int64(1))
```

To drop rows **by condition**, filter instead: `df[~mask]` or `df.loc[~mask]`. `drop` works only with labels:

```python
len(df.drop(df[df["gold"].isna()].index))
```

```
30
```

## 3. labels / axis — the older style

```python
df.drop("tags", axis=1).shape, df.drop([0, 1], axis=0).shape
```

```
((32, 12), (30, 13))
```

## 4. errors — missing labels

```python
df.drop(columns=["needs_review"])
```

```
KeyError: "['needs_review'] not found in axis"
```

`errors='ignore'` is handy in cleanup code that may run on frames with or without a column:

```python
df.drop(columns=["needs_review", "tags"], errors="ignore").shape
```

```
(32, 12)
```

## 5. level — MultiIndex

```python
m = df.dropna(subset=["gold"]).set_index(["model", "lang"]).sort_index()
m.drop("banglish", level="lang").index.unique().tolist()
```

```
[('llm', 'en'), ('tfidf', 'en')]
```

## 6. inplace — deprecated

```python
d = df.copy()
d.drop(columns=["tags"], inplace=True)
d.shape
```

```
(32, 12)
Pandas4Warning: The inplace keyword in DataFrame.drop is deprecated and will be removed in a future version (PDEP-8).
```

## Gotchas

- Keeping a few columns is often clearer than dropping many: `df[['ticket_id', 'gold', 'pred']]`.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `labels` | `None` | label(s) to drop; which axis is set by `axis` |
| `axis` | `0` | `0`/`'index'` rows (default) · `1`/`'columns'` columns |
| `index` | `None` | row label(s) to drop (alternative to `labels` + `axis=0`) |
| `columns` | `None` | column name(s) to drop (alternative to `labels` + `axis=1`) |
| `level` | `None` | for MultiIndex: drop labels at this level |
| `inplace` | `<no_default>` | **deprecated in 3.1** — reassign instead |
| `errors` | `'raise'` | `'raise'` (default) or `'ignore'` missing labels |
