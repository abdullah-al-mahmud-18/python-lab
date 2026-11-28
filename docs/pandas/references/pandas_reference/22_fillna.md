# `DataFrame.fillna`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.fillna.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Replaces missing values with a value, or with per-column values.

**Where you'll use it in the ladder:** Filling `tags` with `''` before string ops, treating a timeout latency as a penalty value in a benchmark (S25), and default values in feature columns (S22).

**Returns:** A new `DataFrame` (or `None` with `inplace=True`).

```python
DataFrame.fillna(value, *, axis=None, inplace=False, limit=None)
```

In pandas 3 the old `method='ffill'` argument is gone. Use `df.ffill()` / `df.bfill()` for forward/backward filling; both are shown at the end.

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

## 1. value — one value for everything

```python
df[["ticket_id", "gold", "tags"]].fillna("missing").iloc[[8, 26, 31]]
```

```
   ticket_id     gold     tags
8       T008  billing  missing
26      T025  missing  missing
31      T030  missing     late
```

A text value in a float column doesn't fit that column's type. pandas 3.1 deprecates silently casting like that, and in a future version it will raise:

```python
df["latency_ms"].fillna("missing").iloc[[22]]
```

```
22    missing
Name: latency_ms, dtype: object
Pandas4Warning: 'str' is not supported as a fill value for float64 dtype. In a future version, calling fillna with an incompatible value will raise. Explicitly cast to a common dtype before filling.
```

So give each column a value of the right type, as in the next example.

## 2. value — a dict, per column (the usual form)

```python
filled = df.fillna({"tags": "", "gold": "UNLABELLED", "latency_ms": 30_000})
filled.loc[[22, 26, 31], ["ticket_id", "gold", "latency_ms", "tags"]]
```

```
   ticket_id        gold  latency_ms  tags
22      T021   technical     30000.0   app
26      T025  UNLABELLED       690.0      
31      T030  UNLABELLED         9.0  late
```

Here a timeout is counted as 30 s (the client timeout), so it **hurts** the latency stats instead of being ignored. That's a deliberate, documented benchmark choice. Compare the means:

```python
df["latency_ms"].mean().round(1), filled["latency_ms"].mean().round(1)
```

```
(np.float64(381.6), np.float64(1307.2))
```

You can also fill from a statistic of the column itself:

```python
df[["ticket_id", "latency_ms"]].fillna({"latency_ms": df["latency_ms"].median()}).iloc[[22]]
```

```
   ticket_id  latency_ms
22      T021       640.0
```

The global median (640 ms) is far off for a tfidf request (~10 ms) and only roughly right for an llm one. That's why the next section fills per group.

## 3. value — group-aware filling

Fill a missing latency with **its model's** median, not the global one. The llm and tfidf latencies differ by 70×. `fillna` with a Series aligned on the row index does it:

```python
med = df.groupby("model")["latency_ms"].transform("median")
df.assign(filled=df["latency_ms"].fillna(med)).iloc[[21, 22, 23]][["ticket_id", "model", "latency_ms", "filled"]]
```

```
   ticket_id  model  latency_ms  filled
21      T020  tfidf        10.0    10.0
22      T021    llm         NaN   705.0
23      T022    llm       770.0   770.0
```

## 4. limit — fill at most n values

```python
df[["tags"]].fillna("", limit=2)["tags"].isna().sum()
```

```
2
```

Of the 4 missing tags, 2 were filled and 2 remain.

## 5. axis — direction for array-like values

`axis` matters with `ffill`/`bfill`, and when `value` is a frame or Series that should align along a given axis. With a scalar it makes no difference:

```python
df[["gold", "pred"]].iloc[[24, 25, 26]].fillna("x", axis=1)
```

```
         gold      pred
24    account   account
25  technical   billing
26          x  delivery
```

## 6. inplace — still allowed here

Unlike most methods, `fillna` keeps `inplace` in pandas 3.1, because it can update values without copying:

```python
d = df.copy()
print(d.fillna({"tags": ""}, inplace=True))
d["tags"].isna().sum()
```

```
   ticket_id        created_at   channel      lang                                       text       gold       pred  confidence  model  latency_ms  tokens  cost_usd                     tags
0       T001  2026-11-01 09:12     email        en         Refund not received for order 1043    billing    billing        0.92  tfidf        12.0       0   0.00000            refund|urgent
1       T002  2026-11-01 10:05      chat  banglish                amar parcel ekhono ashe nai   delivery   delivery        0.81    llm       640.0     210   0.00042                     late
2       T003  2026-11-01 14:40  facebook  banglish         password reset link kaj kortese na    account    account        0.77    llm       710.0     230   0.00046                    login
3       T004  2026-11-02 08:55     email        en           App crashes when I open the cart  technical  technical        0.88  tfidf         9.0       0   0.00000                crash|app
4       T005  2026-11-02 11:20      chat        en                Charged twice for one order    billing    billing        0.95  tfidf        11.0       0   0.00000  refund|duplicate-charge
5       T006  2026-11-02 16:03  facebook  banglish            delivery charge eto beshi keno?    billing   delivery        0.55  tfidf        10.0       0   0.00000                  pricing
6       T007  2026-11-03 09:30     email        en             Cannot log in after the update    account    account        0.83    llm       690.0     220   0.00044                login|app
7       T007  2026-11-03 09:30     email        en             Cannot log in after the update    account    account        0.83    llm       690.0     220   0.00044                login|app
8       T008  2026-11-03 12:15      chat  banglish                    order cancel korte chai    billing    billing        0.62    llm       760.0     240   0.00048                         
9       T009  2026-11-03 18:45     email        en  Package marked delivered but not received   delivery   delivery        0.90    llm       820.0     260   0.00052              late|urgent
10      T010  2026-11-04 10:10  facebook        en                        Where is my order??   delivery   delivery        0.86  tfidf         8.0       0   0.00000                     late
11      T011  2026-11-04 13:25      chat  banglish                   bkash payment fail hoise    billing  technical        0.48  tfidf        12.0       0   0.00000                  payment
12      T012  2026-11-04 15:50     email        en                   Please delete my account    account    account        0.91  tfidf         9.0       0   0.00000                         
13      T013  2026-11-05 09:05      chat        en              Checkout page shows error 500  technical  technical        0.93    llm       680.0     215   0.00043           error-code|app
14      T014  2026-11-05 11:40  facebook  banglish           product vul ashche, change korbo   delivery    billing        0.51    llm       900.0     280   0.00056               wrong-item
15      T015  2026-11-05 17:20     email        en                    Invoice amount is wrong    billing    billing        0.87  tfidf        10.0       0   0.00000                  invoice
16      T015  2026-11-05 17:20     email        en                    Invoice amount is wrong    billing    billing        0.94    llm       700.0     225   0.00045                  invoice
17      T016  2026-11-06 08:30      chat        en                          OTP never arrives    account  technical        0.58  tfidf        11.0       0   0.00000                login|otp
18      T017  2026-11-06 10:45     email  banglish                     rider phone dhorche na   delivery   delivery        0.79    llm       650.0     205   0.00041                     late
19      T018  2026-11-06 14:00  facebook        en                  Discount code not applied    billing    billing        0.74  tfidf         9.0       0   0.00000                  pricing
20      T019  2026-11-07 09:50      chat  banglish                         app e login hoy na    account    account        0.69    llm       730.0     235   0.00047                login|app
21      T020  2026-11-07 12:35     email        en                       Item arrived damaged   delivery   delivery        0.89  tfidf        10.0       0   0.00000        wrong-item|urgent
22      T021  2026-11-07 19:10      chat        en                    Site is very slow today  technical  technical        0.66    llm         NaN     190   0.00038                      app
23      T022  2026-11-08 08:20  facebook  banglish                      taka ferot pabo kobe?    billing    billing        0.72    llm       770.0     245   0.00049                   refund
24      T023  2026-11-08 11:55     email        en            Need to change my email address    account    account        0.84  tfidf         8.0       0   0.00000                         
25      T024  2026-11-08 16:40      chat        en                 Payment page keeps loading  technical    billing        0.53  tfidf        11.0       0   0.00000                  payment
26      T025  2026-11-09 09:15     email        en                           Courier was rude        NaN   delivery        0.71    llm       690.0     220   0.00044                         
27      T026  2026-11-09 13:30  facebook  banglish                      cash on delivery ase?    billing    billing        0.60    llm       740.0     238   0.00048                  pricing
28      T027  2026-11-09 18:05      chat        en               Error code ERR_4031 on login  technical    account        0.57    llm       810.0     255   0.00051         error-code|login
29      T028  2026-11-10 10:00     email        en         Refund still pending after 10 days    billing    billing        0.96  tfidf        12.0       0   0.00000            refund|urgent
30      T029  2026-11-10 12:45      chat  banglish                amar account lock hoye gese    account    account        0.82    llm       700.0     228   0.00046                    login
31      T030  2026-11-10 15:30  facebook        en                Tracking number not working        NaN  technical        0.64  tfidf         9.0       0   0.00000                     late
0
```

## 7. ffill / bfill — instead of the removed method=

Carry the last known value forward, e.g. the last measured latency in a time series of requests:

```python
df["latency_ms"].iloc[19:24].ffill().tolist(), df["latency_ms"].iloc[19:24].bfill().tolist()
```

```
([9.0, 730.0, 10.0, 10.0, 770.0], [9.0, 730.0, 10.0, 770.0, 770.0])
```

```python
df.fillna(method="ffill")
```

```
TypeError: NDFrame.fillna() got an unexpected keyword argument 'method'
```

## Gotchas

- Filling labels with a fake class (`'UNLABELLED'`) and then computing accuracy counts those rows as errors. Drop them for metrics instead.
- Filling numeric NaN with 0 silently drags means down. Pick the value on purpose and write it in the README.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `value` | required | scalar, dict `{col: value}`, Series (by column name) or DataFrame (aligned) |
| `axis` | `None` | axis to fill along (`0`/`1`); matters for Series/DataFrame values |
| `inplace` | `False` | fill in place and return `None` (still supported for `fillna`) |
| `limit` | `None` | fill at most this many NaN per column |
