# `DataFrame.nlargest`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.nlargest.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Returns the `n` rows with the largest values in the given column(s). It's faster than sorting everything. `nsmallest` is the mirror.

**Where you'll use it in the ladder:** Slowest requests (S20), most expensive calls (S20 cost), top-k retrieval scores (S7, S18), and the least confident predictions for review (`nsmallest`).

**Returns:** A `DataFrame` with `n` rows (or more with `keep='all'` and ties).

```python
DataFrame.nlargest(n, columns, keep='first')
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

## 1. n / columns — top rows

```python
df.nlargest(3, "latency_ms")[["ticket_id", "model", "latency_ms"]]
```

```
   ticket_id model  latency_ms
14      T014   llm       900.0
9       T009   llm       820.0
28      T027   llm       810.0
```

`nsmallest` for the least confident predictions:

```python
df.nsmallest(3, "confidence")[["ticket_id", "pred", "confidence"]]
```

```
   ticket_id       pred  confidence
11      T011  technical        0.48
14      T014    billing        0.51
25      T024    billing        0.53
```

A list of columns breaks ties: highest confidence, then highest tokens:

```python
df.nlargest(3, ["confidence", "tokens"])[["ticket_id", "confidence", "tokens"]]
```

```
   ticket_id  confidence  tokens
29      T028        0.96       0
4       T005        0.95       0
16      T015        0.94     225
```

Only numeric columns work; text columns raise:

```python
df.nlargest(3, "text")
```

```
TypeError: Column 'text' has dtype str, cannot use method 'nlargest' with this dtype
```

## 2. keep — ties at the cut-off

Several tfidf requests have the same latency (12 ms). Which ones you get at the edge depends on `keep`:

```python
df[df["model"] == "tfidf"].nlargest(2, "latency_ms")[["ticket_id", "latency_ms"]]
```

```
   ticket_id  latency_ms
0       T001        12.0
11      T011        12.0
```

```python
df[df["model"] == "tfidf"].nlargest(2, "latency_ms", keep="last")[["ticket_id", "latency_ms"]]
```

```
   ticket_id  latency_ms
29      T028        12.0
11      T011        12.0
```

```python
df[df["model"] == "tfidf"].nlargest(2, "latency_ms", keep="all")[["ticket_id", "latency_ms"]]
```

```
   ticket_id  latency_ms
0       T001        12.0
11      T011        12.0
29      T028        12.0
```

`keep='all'` can return more than `n` rows. That's the honest answer when values tie.

## 3. Top-n per group

```python
df.groupby("model", group_keys=False)[["ticket_id", "model", "cost_usd"]].apply(lambda g: g.nlargest(2, "cost_usd"))
```

```
   ticket_id  model  cost_usd
14      T014    llm   0.00056
9       T009    llm   0.00052
0       T001  tfidf   0.00000
3       T004  tfidf   0.00000
```

## Gotchas

- NaN values are never included in the result.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `n` | required | number of rows to return |
| `columns` | required | column name, or list (later columns break ties) |
| `keep` | `'first'` | ties at the cut-off: `'first'`, `'last'`, or `'all'` (keep every tied row) |
