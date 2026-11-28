# `DataFrame.info`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.info.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Prints a summary: index range, each column's non-null count and dtype, and memory use.

**Where you'll use it in the ladder:** Right after loading any dataset: it's the fastest way to see missing values and wrong types (numbers read as text, IDs read as numbers) before they break an eval.

**Returns:** `None`. It prints, or writes to `buf`.

```python
DataFrame.info(verbose=None, buf=None, max_cols=None, memory_usage=None, show_counts=None)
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

## 1. Default output

```python
df.info()
```

```
<class 'pandas.DataFrame'>
RangeIndex: 32 entries, 0 to 31
Data columns (total 13 columns):
 #   Column      Non-Null Count  Dtype  
---  ------      --------------  -----  
 0   ticket_id   32 non-null     str    
 1   created_at  32 non-null     str    
 2   channel     32 non-null     str    
 3   lang        32 non-null     str    
 4   text        32 non-null     str    
 5   gold        30 non-null     str    
 6   pred        32 non-null     str    
 7   confidence  32 non-null     float64
 8   model       32 non-null     str    
 9   latency_ms  31 non-null     float64
 10  tokens      32 non-null     int64  
 11  cost_usd    32 non-null     float64
 12  tags        28 non-null     str    
dtypes: float64(3), int64(1), str(9)
memory usage: 5.9 KB
```

Read it like this: `gold` has 30 non-null of 32, so 2 tickets are unlabelled. `latency_ms` is `float64` with 31 non-null: the one missing value (a timeout) forced floats. `tags` has 28, so 4 tickets have no tags.

## 2. verbose / max_cols — long or short

For wide frames (embedding columns, one-hot features) the per-column list is noise:

```python
df.info(verbose=False)
```

```
<class 'pandas.DataFrame'>
RangeIndex: 32 entries, 0 to 31
Columns: 13 entries, ticket_id to tags
dtypes: float64(3), int64(1), str(9)
memory usage: 5.9 KB
```

`max_cols` switches to the short form automatically when there are more columns than this:

```python
df.info(max_cols=5)
```

```
<class 'pandas.DataFrame'>
RangeIndex: 32 entries, 0 to 31
Columns: 13 entries, ticket_id to tags
dtypes: float64(3), int64(1), str(9)
memory usage: 5.9 KB
```

## 3. memory_usage — how much RAM

The default is an estimate; `'deep'` inspects every string, so it's exact but slower. Check it before deciding a dataset is "too big for pandas":

```python
df.info(memory_usage='deep', verbose=False)
```

```
<class 'pandas.DataFrame'>
RangeIndex: 32 entries, 0 to 31
Columns: 13 entries, ticket_id to tags
dtypes: float64(3), int64(1), str(9)
memory usage: 5.9 KB
```

```python
df.info(memory_usage=False, verbose=False)
```

```
<class 'pandas.DataFrame'>
RangeIndex: 32 entries, 0 to 31
Columns: 13 entries, ticket_id to tags
dtypes: float64(3), int64(1), str(9)
```

Per column, in bytes:

```python
df.memory_usage(deep=True).sort_values(ascending=False).head(4)
```

```
text          1095
created_at     768
tags           506
pred           499
dtype: int64
```

## 4. show_counts — non-null counts

On very large frames counting nulls costs time, so pandas may skip it. `show_counts=True` forces the counts; `False` hides them:

```python
df[['ticket_id', 'gold', 'latency_ms']].info(show_counts=False)
```

```
<class 'pandas.DataFrame'>
RangeIndex: 32 entries, 0 to 31
Data columns (total 3 columns):
 #   Column      Dtype  
---  ------      -----  
 0   ticket_id   str    
 1   gold        str    
 2   latency_ms  float64
dtypes: float64(1), str(2)
memory usage: 1.2 KB
```

## 5. buf — capture the text

Useful to put the summary in a log file or a README:

```python
import io
b = io.StringIO()
df[["gold", "latency_ms"]].info(buf=b)
text = b.getvalue()
print(text.splitlines()[-1])
```

```
memory usage: 874.0 bytes
```

## Gotchas

- `info()` returns `None`. Don't write `x = df.info()`.
- For counts you can use in code: `df.isna().sum()` (missing per column) and `df.dtypes`.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `verbose` | `None` | `True` = one line per column; `False` = short summary only |
| `buf` | `None` | where to write (default `sys.stdout`); any object with `.write()` |
| `max_cols` | `None` | above this many columns, switch to the short summary |
| `memory_usage` | `None` | `True`, `False`, or `'deep'` (measure strings exactly) |
| `show_counts` | `None` | show the non-null counts (`True`/`False`) |
