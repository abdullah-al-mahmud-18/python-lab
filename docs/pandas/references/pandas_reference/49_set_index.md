# `DataFrame.set_index`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.set_index.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Makes one or more columns the row index (labels), so `loc`, `join` and alignment work by those keys.

**Where you'll use it in the ladder:** Indexing results by `ticket_id` or `run_id` for fast lookups and safe alignment, and building time-indexed frames for `resample` (S20).

**Returns:** A new `DataFrame` (or `None` with the deprecated `inplace=True`).

```python
DataFrame.set_index(
    keys,
    *,
    drop=True,
    append=False,
    inplace=<no_default>,
    verify_integrity=<no_default>,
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

## 1. keys — one or more columns

```python
u = df.drop_duplicates(subset="ticket_id", keep="last")
t = u.set_index("ticket_id")
t.loc[["T006", "T015"], ["gold", "pred", "model"]]
```

```
              gold      pred  model
ticket_id                          
T006       billing  delivery  tfidf
T015       billing   billing    llm
```

```python
df.set_index(["model", "ticket_id"]).sort_index().loc["llm"].head(3)[["pred", "confidence"]]
```

```
               pred  confidence
ticket_id                      
T002       delivery        0.81
T003        account        0.77
T007        account        0.83
```

An array or Series can be the index too:

```python
df.set_index(pd.to_datetime(df["created_at"]))[["ticket_id"]].head(2)
```

```
                    ticket_id
created_at                   
2026-11-01 09:12:00      T001
2026-11-01 10:05:00      T002
```

## 2. drop — keep the column too

```python
df.set_index("ticket_id", drop=False)[["ticket_id", "pred"]].head(2)
```

```
          ticket_id      pred
ticket_id                    
T001           T001   billing
T002           T002  delivery
```

## 3. append — add a level

```python
df.set_index("model").set_index("lang", append=True).index[:3].tolist()
```

```
[('tfidf', 'en'), ('llm', 'banglish'), ('llm', 'banglish')]
```

## 4. verify_integrity — deprecated; check uniqueness yourself

A key index should be unique. The deprecated flag still works:

```python
df.set_index("ticket_id", verify_integrity=True)
```

```
ValueError: Index has duplicate keys: Index(['T007', 'T015'], dtype='str', name='ticket_id')
Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated and will be removed in a future version. Directly check the result.index.is_unique instead.
```

The recommended way is to check explicitly:

```python
idx = df.set_index("ticket_id").index
idx.is_unique, idx[idx.duplicated()].tolist()
```

```
(False, ['T007', 'T015'])
```

## 5. inplace — deprecated

```python
d = df.copy()
d.set_index("ticket_id", inplace=True)
d.index.name
```

```
ticket_id
Pandas4Warning: The inplace keyword in DataFrame.set_index is deprecated and will be removed in a future version (PDEP-8).
```

## Gotchas

- `reset_index` (file 37) undoes `set_index`.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `keys` | required | column label(s), or arrays/Series to use as the index |
| `drop` | `True` | remove the column(s) after making them the index |
| `append` | `False` | add to the existing index (making a MultiIndex) |
| `inplace` | `<no_default>` | **deprecated in 3.1** — reassign instead |
| `verify_integrity` | `<no_default>` | **deprecated since 3.0** — check `result.index.is_unique` instead |
