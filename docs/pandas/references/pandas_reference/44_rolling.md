# `DataFrame.rolling`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rolling.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Moving-window calculations: rolling mean, sum, quantile over the last *n* rows or the last *n* time units.

**Where you'll use it in the ladder:** Smoothed accuracy/latency over time to see drift and regressions (S17, S20 online eval), and moving p95 latency during load tests (S21).

**Returns:** A `Rolling` (or `Window`) object. Call an aggregation (`.mean()`, `.sum()`, `.quantile()`, `.agg()`) on it.

```python
DataFrame.rolling(
    window,
    min_periods=None,
    center=False,
    win_type=None,
    on=None,
    closed=None,
    step=None,
    method='single',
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

## 1. window — last n rows

```python
t = df.assign(created_at=pd.to_datetime(df["created_at"]), correct=df["gold"] == df["pred"])
```

```python
lab = t.dropna(subset=["gold"]).sort_values("created_at")
lab.assign(acc_roll5=lab["correct"].rolling(5).mean())[["ticket_id", "correct", "acc_roll5"]].head(7)
```

```
  ticket_id  correct  acc_roll5
0      T001     True        NaN
1      T002     True        NaN
2      T003     True        NaN
3      T004     True        NaN
4      T005     True        1.0
5      T006    False        0.8
6      T007     True        0.8
```

The first 4 rows are NaN: a window of 5 needs 5 values.

## 2. min_periods — allow partial windows

```python
lab["correct"].rolling(5, min_periods=1).mean().head(5).round(2).tolist()
```

```
[1.0, 1.0, 1.0, 1.0, 1.0]
```

## 3. window as time + on — last n days

A time window covers "the last 2 days" however many rows that is. That's the right choice for irregular event data such as tickets or requests:

```python
lab.rolling("2D", on="created_at")["correct"].mean().round(2).head(6).tolist()
```

```
[1.0, 1.0, 1.0, 1.0, 1.0, 0.83]
```

## 4. closed — include the window edges?

For time windows the default is `'right'`: the window is (t − 1D, t], so it includes the current row. `'left'` is [t − 1D, t) and excludes the current row, which you want for "history before this request". `'both'` and `'neither'` include or exclude both ends; they differ from `'right'`/`'left'` only when an event falls exactly 1 day earlier:

```python
c = lab.set_index("created_at")["correct"]
pd.DataFrame({c_: c.rolling("1D", closed=c_).count() for c_ in ["right", "left", "both", "neither"]}).head(5)
```

```
                     right  left  both  neither
created_at                                     
2026-11-01 09:12:00    1.0   NaN   1.0      NaN
2026-11-01 10:05:00    2.0   1.0   2.0      1.0
2026-11-01 14:40:00    3.0   2.0   3.0      2.0
2026-11-02 08:55:00    4.0   3.0   4.0      3.0
2026-11-02 11:20:00    3.0   2.0   3.0      2.0
```

## 5. center — centred windows

A centred window uses values on both sides. It's good for plots, never for monitoring, because it looks into the future:

```python
lab["confidence"].rolling(3, center=True).mean().round(3).head(4).tolist()
```

```
[nan, 0.833, 0.82, 0.867]
```

## 6. step — evaluate fewer windows

```python
lab["confidence"].rolling(3, step=5).mean().round(3)
```

```
0       NaN
5     0.793
10    0.793
15    0.770
20    0.740
25    0.697
Name: confidence, dtype: float64
```

## 7. win_type — weighted windows

Weights from SciPy window functions. `'triang'` weights the middle values more; `'gaussian'` needs `std=` in the aggregation:

```python
lab["confidence"].rolling(5, win_type="triang").mean().round(3).tolist()[4:8]
```

```
[0.84, 0.827, 0.812, 0.769]
```

```python
lab["confidence"].rolling(5, win_type="gaussian").mean(std=1.5).round(3).tolist()[4:8]
```

```
[0.845, 0.823, 0.804, 0.782]
```

## 8. method — table (numba)

`'table'` passes all columns of the window at once to a numba-compiled function. It needs `engine='numba'` in the aggregation:

```python
lab[["confidence", "tokens"]].rolling(3, method="table").mean(engine="numba").round(2).tail(3)
```

```
    confidence  tokens
28        0.57  164.33
29        0.71  164.33
30        0.78  161.00
```

Without `engine='numba'`, `method='table'` fails with an unhelpful error:

```python
lab[["confidence", "tokens"]].rolling(3, method="table").mean().round(2).tail(1)
```

```
ValueError: Buffer has wrong number of dimensions (expected 1, got 2)
```

## 9. Rolling p95 latency

```python
r = t.dropna(subset=["latency_ms"]).query("model == 'llm'").sort_values("created_at")
r.assign(p95=r["latency_ms"].rolling(5).quantile(0.95))[["ticket_id", "latency_ms", "p95"]].tail(4)
```

```
   ticket_id  latency_ms    p95
26      T025       690.0  762.0
27      T026       740.0  764.0
28      T027       810.0  802.0
30      T029       700.0  802.0
```

## Gotchas

- Sort by time before rolling; the window follows row order.
- Related: `expanding()` (all rows so far, a cumulative mean) and `ewm()` (exponentially weighted).

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `window` | required | window size: an int (rows) or an offset like `'2D'` (time-based) |
| `min_periods` | `None` | minimum observations needed for a result (otherwise NaN) |
| `center` | `False` | label the window at its centre instead of its right edge |
| `win_type` | `None` | weighted window (`'triang'`, `'gaussian'`, …; needs SciPy) |
| `on` | `None` | datetime column for time-based windows (instead of the index) |
| `closed` | `None` | which window ends are inclusive: `'right'`, `'left'`, `'both'`, `'neither'` |
| `step` | `None` | evaluate every `step` rows only |
| `method` | `'single'` | `'single'` (column by column) or `'table'` (whole frame, numba only) |
