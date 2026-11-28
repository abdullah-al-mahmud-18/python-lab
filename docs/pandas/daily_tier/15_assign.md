# `DataFrame.assign`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.assign.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Returns a **new** DataFrame with columns added or replaced. The original is untouched.

**Where you'll use it in the ladder:** Adding `correct`, `needs_review`, `cost_per_1k` and similar derived columns inside readable method chains (S1, S5, S20).

**Returns:** A new `DataFrame` (the original is unchanged).

```python
DataFrame.assign(**kwargs)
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

## 1. **kwargs — values

A scalar is broadcast to every row; a Series is aligned on the index:

```python
out = df.assign(run_id="run-42", conf_pct=df["confidence"] * 100)
out[["ticket_id", "run_id", "conf_pct"]].head(3)
```

```
  ticket_id  run_id  conf_pct
0      T001  run-42      92.0
1      T002  run-42      81.0
2      T003  run-42      77.0
```

```python
"run_id" in df.columns     # df itself did not change
```

```
False
```

## 2. **kwargs — callables (the useful form)

A function receives the DataFrame **as it is at that point in the chain**. That's what makes `assign` work after filters, where `df[...]` would refer to the wrong frame:

```python
(df[df["gold"].notna()]
   .assign(correct=lambda d: d["gold"] == d["pred"])
   .groupby("model")["correct"].mean())
```

```
model
llm      0.875000
tfidf    0.714286
Name: correct, dtype: float64
```

## 3. **kwargs — later columns can use earlier ones

Keywords are evaluated in order, so a later callable can use a column created earlier in the same call:

```python
df.assign(
    cost_per_1k_tickets=lambda d: d["cost_usd"] * 1000,
    expensive=lambda d: d["cost_per_1k_tickets"] > 0.5,
)[["ticket_id", "model", "cost_per_1k_tickets", "expensive"]].head(4)
```

```
  ticket_id  model  cost_per_1k_tickets  expensive
0      T001  tfidf                 0.00      False
1      T002    llm                 0.42      False
2      T003    llm                 0.46      False
3      T004  tfidf                 0.00      False
```

## 4. **kwargs — replacing a column

```python
df.assign(created_at=lambda d: pd.to_datetime(d["created_at"]))["created_at"].dtype
```

```
datetime64[us]
```

Column names must be valid Python identifiers. For names with spaces, unpack a dict:

```python
df.assign(**{"latency (s)": df["latency_ms"] / 1000})[["ticket_id", "latency (s)"]].head(2)
```

```
  ticket_id  latency (s)
0      T001        0.012
1      T002        0.640
```

## Gotchas

- `assign` vs `df['col'] = …`: `assign` returns a new frame (good for chains); bracket assignment changes `df` itself.
- A non-callable value refers to the *original* frame. After a filter, use a lambda, or the Series aligns on the index and gives NaN or the wrong rows.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `**kwargs` | — | `new_col=value`, where the value is a scalar, array/Series, or a function of the DataFrame |
