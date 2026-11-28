# `pandas.to_datetime`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.to_datetime.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Converts strings, numbers (epoch) or date components into pandas datetimes.

**Where you'll use it in the ladder:** Making `created_at` usable for time-based analysis: tickets per day, cost per week, latency over a load test (S2, S20, S21), and log timestamps from traces.

**Returns:** A datetime `Series` / `DatetimeIndex` / `Timestamp`, matching the input.

```python
pandas.to_datetime(
    arg,
    errors='raise',
    dayfirst=False,
    yearfirst=False,
    utc=False,
    format=None,
    exact=<no_default>,
    unit=None,
    origin='unix',
    cache=True,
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

## 1. arg — strings, numbers, components

```python
ts = pd.to_datetime(df["created_at"])
ts.dtype, ts.iloc[0]
```

```
(dtype('<M8[us]'), Timestamp('2026-11-01 09:12:00'))
```

```python
ts.dt.day_name().value_counts().head(3)
```

```
created_at
Tuesday    7
Sunday     6
Monday     6
Name: count, dtype: int64
```

A DataFrame (or dict) with `year`, `month`, `day` (and optionally `hour` …) columns builds dates from parts:

```python
pd.to_datetime(pd.DataFrame({"year": [2026, 2026], "month": [11, 12], "day": [1, 5]}))
```

```
0   2026-11-01
1   2026-12-05
dtype: datetime64[us]
```

## 2. format — tell it the layout

An explicit format is fast and never ambiguous. Use it for anything non-ISO:

```python
pd.to_datetime(pd.Series(["01/11/2026 09:12", "13/11/2026 18:05"]), format="%d/%m/%Y %H:%M")
```

```
0   2026-11-01 09:12:00
1   2026-11-13 18:05:00
dtype: datetime64[us]
```

`'ISO8601'` accepts any ISO variant; `'mixed'` guesses each element separately. It's slow and risky, so use it only for messy logs:

```python
pd.to_datetime(pd.Series(["2026-11-01", "2026-11-01T09:12:00Z", "2026-11-01 09:12:00.123"]), format="ISO8601", utc=True)
```

```
0   2026-11-01 00:00:00.000+00:00
1   2026-11-01 09:12:00.000+00:00
2   2026-11-01 09:12:00.123+00:00
dtype: datetime64[us, UTC]
```

```python
pd.to_datetime(pd.Series(["2026-11-01", "Nov 2, 2026", "03/11/2026"]), format="mixed", dayfirst=True)
```

```
0   2026-01-11
1   2026-11-02
2   2026-11-03
dtype: datetime64[us]
```

Without a format, pandas infers one from the **first** value and applies it to all. A different layout later raises:

```python
pd.to_datetime(pd.Series(["2026-11-01", "01/11/2026"]))
```

```
ValueError: time data "01/11/2026" doesn't match format "%Y-%m-%d". You might want to try:
```

## 3. errors — bad values

`'coerce'` turns unparseable values into `NaT` (missing). Then you can count and inspect them:

```python
raw = pd.Series(["2026-11-01 09:12", "not a date", "2026-13-01 00:00"])
pd.to_datetime(raw, errors="coerce")
```

```
0   2026-11-01 09:12:00
1                   NaT
2                   NaT
dtype: datetime64[us]
```

```python
pd.to_datetime(raw)
```

```
ValueError: time data "not a date" doesn't match format "%Y-%m-%d %H:%M". You might want to try:
```

## 4. dayfirst / yearfirst — ambiguous dates

```python
pd.to_datetime("01/11/2026"), pd.to_datetime("01/11/2026", dayfirst=True)
```

```
(Timestamp('2026-01-11 00:00:00'), Timestamp('2026-11-01 00:00:00'))
```

```python
pd.to_datetime("26/11/01", yearfirst=True)
```

```
2026-11-01 00:00:00
```

Bangladesh writes dates day-first (01/11/2026 = 1 November). `dayfirst` is a hint, not a guarantee; an explicit `format` is safer.

## 5. unit / origin — epoch numbers

APIs and logs often store Unix timestamps. Seconds and milliseconds are both common, and `unit` must match:

```python
pd.to_datetime([1793524320], unit="s"), pd.to_datetime([1793524320000], unit="ms")
```

```
(DatetimeIndex(['2026-11-01 09:12:00'], dtype='datetime64[us]', freq=None), DatetimeIndex(['2026-11-01 09:12:00'], dtype='datetime64[us]', freq=None))
```

`origin` changes the reference date. Here it's "days since the eval started":

```python
pd.to_datetime([0, 1, 7], unit="D", origin="2026-11-01")
```

```
DatetimeIndex(['2026-11-01', '2026-11-02', '2026-11-08'], dtype='datetime64[us]', freq=None)
```

## 6. utc — timezone-aware output

Mixing timezones (Dhaka +06:00 and UTC) without `utc=True` gives an `object` column or an error. Normalize to UTC, then convert for display:

```python
mixed = pd.Series(["2026-11-01 09:12+06:00", "2026-11-01 03:30+00:00"])
u = pd.to_datetime(mixed, utc=True)
print(u)
print(u.dt.tz_convert("Asia/Dhaka"))
```

```
0   2026-11-01 03:12:00+00:00
1   2026-11-01 03:30:00+00:00
dtype: datetime64[us, UTC]
0   2026-11-01 09:12:00+06:00
1   2026-11-01 09:30:00+06:00
dtype: datetime64[us, Asia/Dhaka]
```

## 7. exact — partial matches

With `exact=False`, the format can match **part** of the string, which is useful when timestamps are embedded in log lines:

```python
pd.to_datetime(pd.Series(["[2026-11-01] request ok"]), format="%Y-%m-%d", exact=False)
```

```
0   2026-11-01
dtype: datetime64[us]
```

```python
pd.to_datetime(pd.Series(["[2026-11-01] request ok"]), format="%Y-%m-%d")
```

```
ValueError: time data "[2026-11-01] request ok" doesn't match format "%Y-%m-%d". You might want to try:
```

## 8. cache — repeated values

With `cache=True` (default), each **unique** string is parsed once. Logs with many repeated timestamps get much faster; the results are identical:

```python
pd.to_datetime(pd.concat([df["created_at"]] * 100), cache=False).equals(pd.to_datetime(pd.concat([df["created_at"]] * 100)))
```

```
True
```

## Gotchas

- `NaT` is the datetime version of NaN; `isna()` detects it.
- In pandas 3, datetimes default to microsecond resolution (`datetime64[us]`).

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `arg` | required | strings, numbers, list/Series, or a DataFrame/dict of year/month/day… columns |
| `errors` | `'raise'` | `'raise'` (default) or `'coerce'` (invalid → `NaT`) |
| `dayfirst` | `False` | parse `01/11` as 1 November |
| `yearfirst` | `False` | parse `26/11/01` with the year first |
| `utc` | `False` | return timezone-aware UTC datetimes |
| `format` | `None` | explicit `strftime` format, `'ISO8601'`, or `'mixed'` |
| `exact` | `<no_default>` | `True` (default) the format must match the whole string; `False` it may match a part |
| `unit` | `None` | unit of numeric input: `'s'`, `'ms'`, `'us'`, `'ns'`, `'D'` |
| `origin` | `'unix'` | reference date for numeric input (default `'unix'` = 1970-01-01) |
| `cache` | `True` | cache conversions of repeated values (speed) |
