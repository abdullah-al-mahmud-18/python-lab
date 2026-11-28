# `DataFrame.resample`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.resample.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Groups rows into regular **time** buckets (per hour, day, week …): `groupby` for time.

**Where you'll use it in the ladder:** Cost and token usage per day/week (S20 LLMOps dashboards), requests per minute during a load test (S21), and accuracy over time to spot drift (S17 "success dropped and no code changed").

**Returns:** A `Resampler`. Call an aggregation (`.sum()`, `.mean()`, `.agg()`, `.size()`) on it.

```python
DataFrame.resample(
    rule,
    closed=None,
    label=None,
    convention='start',
    on=None,
    level=None,
    origin='start_day',
    offset=None,
    group_keys=False,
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

## 1. rule / on — bucket size and which column

```python
t = df.assign(created_at=pd.to_datetime(df["created_at"]), correct=df["gold"] == df["pred"])
```

```python
t.resample("D", on="created_at").agg(tickets=("ticket_id", "size"), cost_usd=("cost_usd", "sum"), accuracy=("correct", "mean")).round(4).head(5)
```

```
            tickets  cost_usd  accuracy
created_at                             
2026-11-01        3    0.0009    1.0000
2026-11-02        3    0.0000    0.6667
2026-11-03        4    0.0019    1.0000
2026-11-04        3    0.0000    0.6667
2026-11-05        4    0.0014    0.7500
```

Weekly buckets (each labelled with its end date, a Sunday):

```python
t.resample("W", on="created_at")["tokens"].sum()
```

```
created_at
2026-11-01     440
2026-11-08    2535
2026-11-15     941
Freq: W-SUN, Name: tokens, dtype: int64
```

Empty buckets appear (they're not dropped); sizes are 0 and means are NaN:

```python
t.resample("6h", on="created_at")["ticket_id"].size().head(6)
```

```
created_at
2026-11-01 06:00:00    2
2026-11-01 12:00:00    1
2026-11-01 18:00:00    0
2026-11-02 00:00:00    0
2026-11-02 06:00:00    2
2026-11-02 12:00:00    1
Freq: 6h, Name: ticket_id, dtype: int64
```

## 2. closed / label — bucket edges

For 12-hour buckets: is 12:00 the end of the morning bucket or the start of the afternoon one? And is a bucket named by its start or its end?

```python
x = t.set_index("created_at")["ticket_id"]
print(x.resample("12h").size().head(3))
print(x.resample("12h", closed="right", label="right").size().head(3))
```

```
created_at
2026-11-01 00:00:00    2
2026-11-01 12:00:00    1
2026-11-02 00:00:00    2
Freq: 12h, Name: ticket_id, dtype: int64
created_at
2026-11-01 12:00:00    2
2026-11-02 00:00:00    1
2026-11-02 12:00:00    2
Freq: 12h, Name: ticket_id, dtype: int64
```

## 3. origin / offset — where buckets start

Default buckets start at midnight (`'start_day'`). `offset` shifts them, e.g. to a business day that starts at 09:00; `origin='start'` starts at the first timestamp:

```python
x.resample("D", offset="9h").size().head(3)
```

```
created_at
2026-11-01 09:00:00    4
2026-11-02 09:00:00    2
2026-11-03 09:00:00    4
Freq: D, Name: ticket_id, dtype: int64
```

```python
x.resample("D", origin="start").size().head(3)
```

```
created_at
2026-11-01 09:12:00    4
2026-11-02 09:12:00    2
2026-11-03 09:12:00    4
Freq: D, Name: ticket_id, dtype: int64
```

## 4. level — MultiIndex

```python
m = t.set_index(["model", "created_at"])
m.groupby(level="model").resample("5D", level="created_at")["cost_usd"].sum().round(5)
```

```
model  created_at
llm    2026-11-01    0.00420
       2026-11-06    0.00364
tfidf  2026-11-01    0.00000
       2026-11-06    0.00000
Name: cost_usd, dtype: float64
```

## 5. group_keys — apply results

This matters when the applied function returns a same-shaped (transform-like) result. With `True`, the bucket label becomes an extra outer index level:

```python
cost = t.set_index("created_at")["cost_usd"]
print(cost.resample("5D", group_keys=True).apply(lambda s: s * 1000).head(3))
print(cost.resample("5D", group_keys=False).apply(lambda s: s * 1000).head(3))
```

```
created_at  created_at         
2026-11-01  2026-11-01 09:12:00    0.00
            2026-11-01 10:05:00    0.42
            2026-11-01 14:40:00    0.46
Name: cost_usd, dtype: float64
created_at
2026-11-01 09:12:00    0.00
2026-11-01 10:05:00    0.42
2026-11-01 14:40:00    0.46
Name: cost_usd, dtype: float64
```

## 6. convention — PeriodIndex only

For period-indexed data (e.g. monthly periods), `convention` says whether, when **upsampling**, each value goes to the start or the end of its period. October's 100 lands in October's first week or its last:

```python
monthly = pd.Series([100, 120], index=pd.period_range("2026-10", periods=2, freq="M"))
print(monthly.resample("W", convention="start").asfreq().head(2))
print(monthly.resample("W", convention="end").asfreq().head(2))
```

```
2026-09-28/2026-10-04    100.0
2026-10-05/2026-10-11      NaN
Freq: W-SUN, dtype: float64
2026-10-26/2026-11-01    100.0
2026-11-02/2026-11-08      NaN
Freq: W-SUN, dtype: float64
```

## 7. Per-group time series

`groupby` + `resample`: daily cost per model, as a wide table for a dashboard:

```python
t.groupby("model").resample("D", on="created_at")["cost_usd"].sum().unstack(0).round(5).head(4)
```

```
model           llm  tfidf
created_at                
2026-11-01  0.00088    0.0
2026-11-02  0.00000    0.0
2026-11-03  0.00188    0.0
2026-11-04  0.00000    0.0
```

## Gotchas

- The index (or `on` column) must be datetime, so run `pd.to_datetime` first.
- `'M'` (month end) was renamed `'ME'`; use `'MS'` for month start. Hours are lower-case `'h'`.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `rule` | required | bucket size: `'h'`, `'6h'`, `'D'`, `'W'`, `'MS'`, … |
| `closed` | `None` | which bucket edge is inclusive: `'left'` or `'right'` |
| `label` | `None` | label each bucket by its `'left'` or `'right'` edge |
| `convention` | `'start'` | `PeriodIndex` only: `'start'` or `'end'` of the period |
| `on` | `None` | datetime column to use instead of the index |
| `level` | `None` | datetime level of a MultiIndex to use |
| `origin` | `'start_day'` | where buckets start: `'start_day'` (default), `'start'`, `'epoch'`, a Timestamp … |
| `offset` | `None` | shift the bucket edges by a timedelta (e.g. `'2h'`) |
| `group_keys` | `False` | include group keys in `.apply()` results |
