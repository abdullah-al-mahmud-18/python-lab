# `DataFrame.sort_values`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.sort_values.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Sorts rows by one or more columns (or columns by a row, with `axis=1`).

**Where you'll use it in the ladder:** Ranking: least-confident predictions for review (S3 cascade threshold), slowest requests (S20), best runs in a leaderboard (S31).

**Returns:** A sorted `DataFrame` (or `None` with the deprecated `inplace=True`).

```python
DataFrame.sort_values(
    by,
    *,
    axis=0,
    ascending=True,
    inplace=<no_default>,
    kind='quicksort',
    na_position='last',
    ignore_index=False,
    key=None,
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

## 1. by / ascending — what and which direction

```python
df.sort_values('confidence')[["ticket_id", "gold", "pred", "confidence", "model"]].head(4)
```

```
   ticket_id       gold       pred  confidence  model
11      T011    billing  technical        0.48  tfidf
14      T014   delivery    billing        0.51    llm
25      T024  technical    billing        0.53  tfidf
5       T006    billing   delivery        0.55  tfidf
```

```python
df.sort_values('confidence', ascending=False)[["ticket_id", "gold", "pred", "confidence", "model"]].head(3)
```

```
   ticket_id     gold     pred  confidence  model
29      T028  billing  billing        0.96  tfidf
4       T005  billing  billing        0.95  tfidf
16      T015  billing  billing        0.94    llm
```

Several columns, each with its own direction: by model A→Z, then by confidence high→low within each model:

```python
df.sort_values(['model', 'confidence'], ascending=[True, False])[['model', 'ticket_id', 'confidence']].head(5)
```

```
   model ticket_id  confidence
16   llm      T015        0.94
13   llm      T013        0.93
9    llm      T009        0.90
6    llm      T007        0.83
7    llm      T007        0.83
```

## 2. na_position — where NaN goes

The timed-out request (T021, latency NaN) goes last by default, whatever the direction:

```python
df.sort_values('latency_ms', ascending=False)[['ticket_id', 'latency_ms']].tail(2)
```

```
   ticket_id  latency_ms
24      T023         8.0
22      T021         NaN
```

```python
df.sort_values('latency_ms', na_position='first')[['ticket_id', 'latency_ms']].head(2)
```

```
   ticket_id  latency_ms
22      T021         NaN
10      T010         8.0
```

## 3. ignore_index — renumber

```python
df.sort_values('confidence', ignore_index=True)[['ticket_id', 'confidence']].head(3)
```

```
  ticket_id  confidence
0      T011        0.48
1      T014        0.51
2      T024        0.53
```

## 4. kind — stable sorts

When values tie, a **stable** sort keeps their original order. `'quicksort'` (default) is not guaranteed stable for single columns; multi-column sorts are always stable. That matters when you sort twice in steps:

```python
ties = df[df["confidence"].isin([0.83, 0.87, 0.94])][["ticket_id", "model", "confidence"]]
ties.sort_values("model", kind="stable")
```

```
   ticket_id  model  confidence
6       T007    llm        0.83
7       T007    llm        0.83
16      T015    llm        0.94
15      T015  tfidf        0.87
```

## 5. key — transform before comparing

`key` receives each `by` column as a Series and returns a Series to sort by. Here: case-insensitive text, then by text length:

```python
df.sort_values('text', key=lambda s: s.str.lower())[['ticket_id', 'text']].head(3)
```

```
   ticket_id                              text
30      T029       amar account lock hoye gese
1       T002       amar parcel ekhono ashe nai
3       T004  App crashes when I open the cart
```

```python
df.sort_values('text', key=lambda s: s.str.len())[['ticket_id', 'text']].head(3)
```

```
   ticket_id                text
26      T025    Courier was rude
17      T016   OTP never arrives
20      T019  app e login hoy na
```

Custom order for labels (e.g. a severity ranking):

```python
order = {"technical": 0, "account": 1, "billing": 2, "delivery": 3}
df.sort_values("pred", key=lambda s: s.map(order))["pred"].drop_duplicates().tolist()
```

```
['technical', 'account', 'billing', 'delivery']
```

## 6. axis — sort columns instead of rows

Rare: reorder **columns** by the values of a row. Here the metric columns of a small table are ordered by the `llm` row:

```python
m = pd.DataFrame({"billing": [0.8, 0.9], "account": [0.9, 1.0], "technical": [0.6, 0.5]}, index=["tfidf", "llm"])
m.sort_values("llm", axis=1, ascending=False)
```

```
       account  billing  technical
tfidf      0.9      0.8        0.6
llm        1.0      0.9        0.5
```

## 7. inplace — deprecated

```python
d = df.copy()
d.sort_values("confidence", inplace=True)
d["ticket_id"].iloc[0]
```

```
T011
Pandas4Warning: The inplace keyword in DataFrame.sort_values is deprecated and will be removed in a future version (PDEP-8).
```

## Gotchas

- To sort by the **index**, use `sort_index()`.
- For just the top/bottom k rows, `nlargest`/`nsmallest` (file 38) is faster than sorting everything.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `by` | required | column name or list of names to sort by |
| `axis` | `0` | `0` sort rows (default) · `1` sort columns by the values in a row |
| `ascending` | `True` | `True`/`False`, or a list with one bool per `by` column |
| `inplace` | `<no_default>` | **deprecated in 3.1** — reassign instead |
| `kind` | `'quicksort'` | algorithm: `'quicksort'`, `'mergesort'`, `'heapsort'`, `'stable'` |
| `na_position` | `'last'` | `'last'` (default) or `'first'` for NaN |
| `ignore_index` | `False` | renumber the result 0…n−1 |
| `key` | `None` | function applied to each `by` column before sorting |
