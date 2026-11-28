# `DataFrame.rename`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rename.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Renames columns and/or index labels using a dict or a function.

**Where you'll use it in the ladder:** Making result tables readable before `to_markdown` (README tables), aligning column names before `merge`/`concat` (S5, S11), and adding prefixes to model-specific columns.

**Returns:** A new `DataFrame` (or `None` with the deprecated `inplace=True`).

```python
DataFrame.rename(
    mapper=None,
    *,
    index=None,
    columns=None,
    axis=None,
    copy=<no_default>,
    inplace=<no_default>,
    level=None,
    errors='ignore',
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

## 1. columns — the common case

```python
df.rename(columns={"gold": "label", "pred": "prediction"})[["ticket_id", "label", "prediction"]].head(2)
```

```
  ticket_id     label prediction
0      T001   billing    billing
1      T002  delivery   delivery
```

A function is applied to every name:

```python
df.rename(columns=str.upper).columns[:4].tolist()
```

```
['TICKET_ID', 'CREATED_AT', 'CHANNEL', 'LANG']
```

```python
df[["confidence", "latency_ms"]].rename(columns=lambda c: f"tfidf_{c}").columns.tolist()
```

```
['tfidf_confidence', 'tfidf_latency_ms']
```

## 2. index — rename row labels

```python
acc = df.dropna(subset=["gold"]).assign(c=lambda d: d.gold == d.pred).groupby("model")["c"].mean()
acc.to_frame().rename(index={"tfidf": "TF-IDF + LogReg", "llm": "LLM (Groq)"})
```

```
                        c
model                    
LLM (Groq)       0.875000
TF-IDF + LogReg  0.714286
```

## 3. mapper / axis — one mapping, choose the axis

```python
df.rename({"gold": "label"}, axis="columns").columns[5]
```

```
label
```

```python
df.head(2).rename({0: "first", 1: "second"}, axis="index").index.tolist()
```

```
['first', 'second']
```

`mapper` plus `columns=` at the same time is an error:

```python
df.rename({"gold": "y"}, columns={"pred": "yhat"})
```

```
TypeError: Cannot specify both 'mapper' and any of 'index' or 'columns'
```

## 4. errors — missing keys

By default an unknown key is silently ignored. That's a typo trap; `errors='raise'` catches it:

```python
df.rename(columns={"glod": "label"}).columns[5]
```

```
gold
```

```python
df.rename(columns={"glod": "label"}, errors="raise")
```

```
KeyError: "['glod'] not found in axis"
```

## 5. level — MultiIndex

```python
r = df.dropna(subset=["gold"]).groupby("model").agg({"confidence": ["mean", "max"]})
print(r.columns.tolist())
r.rename(columns={"mean": "avg"}, level=1).columns.tolist()
```

```
[('confidence', 'mean'), ('confidence', 'max')]
[('confidence', 'avg'), ('confidence', 'max')]
```

## 6. copy / inplace — deprecated

```python
d = df.copy()
d.rename(columns={"gold": "label"}, inplace=True, copy=False)
"label" in d.columns
```

```
True
Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
Pandas4Warning: The copy keyword is deprecated and will be removed in a future version. Copy-on-Write is active in pandas since 3.0 which utilizes a lazy copy mechanism that defers copies until necessary. Use .copy() to make an eager copy if necessary.
```

## Gotchas

- To set *all* column names at once, assign `df.columns = [...]`; `rename` is for changing some of them.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `mapper` | `None` | dict or function, used with `axis` to say what to rename |
| `index` | `None` | dict or function for index labels |
| `columns` | `None` | dict or function for column names |
| `axis` | `None` | which axis `mapper` targets: `'index'`/`0` or `'columns'`/`1` |
| `copy` | `<no_default>` | **deprecated** — no effect under Copy-on-Write |
| `inplace` | `<no_default>` | **deprecated in 3.1** — reassign instead |
| `level` | `None` | for MultiIndex: only rename labels in this level |
| `errors` | `'ignore'` | `'ignore'` (default) or `'raise'` if a key isn't found |
