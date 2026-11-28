# `DataFrame.describe`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.describe.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Summary statistics per column: count, mean, std, min, percentiles, max for numbers; count, unique, top, freq for text.

**Where you'll use it in the ladder:** First look at latency/cost/confidence distributions (S2 p95, S20 cost, S25 tokens/sec), and sanity checks on new datasets (S32).

**Returns:** A `DataFrame` of statistics (one column per described column).

```python
DataFrame.describe(percentiles=None, include=None, exclude=None)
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

## 1. Default — numeric columns only

```python
df.describe().round(4)
```

```
       confidence  latency_ms    tokens  cost_usd
count     32.0000     31.0000   32.0000   32.0000
mean       0.7594    381.6452  122.3750    0.0002
std        0.1467    368.9039  117.8377    0.0002
min        0.4800      8.0000    0.0000    0.0000
25%        0.6350     10.0000    0.0000    0.0000
50%        0.8000    640.0000  197.5000    0.0004
75%        0.8825    705.0000  228.5000    0.0005
max        0.9600    900.0000  280.0000    0.0006
```

`count` is the number of **non-null** values: `latency_ms` shows 31. `tokens` and `cost_usd` mix two very different populations (tfidf = 0, llm > 0), so their mean describes neither. Group first:

```python
df.groupby("model")["latency_ms"].describe().round(1)
```

```
       count   mean   std    min    25%    50%    75%    max
model                                                       
llm     16.0  730.0  68.3  640.0  690.0  705.0  762.5  900.0
tfidf   15.0   10.1   1.4    8.0    9.0   10.0   11.0   12.0
```

## 2. percentiles — the tail matters

For latency, the median and the mean hide the tail. Ask for p90/p95/p99, which are the numbers in an SLO:

```python
df.loc[df["model"] == "llm", ["latency_ms"]].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(1)
```

```
       latency_ms
count        16.0
mean        730.0
std          68.3
min         640.0
50%         705.0
90%         815.0
95%         840.0
99%         888.0
max         900.0
```

The median (50%) is always included, even if you leave it out of the list.

## 3. include / exclude — which dtypes

Text columns get a different summary: `unique` = number of distinct values, `top` = most common, `freq` = its count:

```python
df.describe(include="str")
```

```
       ticket_id        created_at channel lang                            text     gold     pred model  tags
count         32                32      32   32                              32       30       32    32    28
unique        30                30       3    2                              30        4        4     2    17
top         T007  2026-11-03 09:30   email   en  Cannot log in after the update  billing  billing   llm  late
freq           2                 2      13   21                               2       11       11    17     4
```

```python
df.describe(include="all").iloc[:, [0, 5, 7, 8]]
```

```
       ticket_id     gold  confidence model
count         32       30   32.000000    32
unique        30        4         NaN     2
top         T007  billing         NaN   llm
freq           2       11         NaN    17
mean         NaN      NaN    0.759375   NaN
std          NaN      NaN    0.146704   NaN
min          NaN      NaN    0.480000   NaN
25%          NaN      NaN    0.635000   NaN
50%          NaN      NaN    0.800000   NaN
75%          NaN      NaN    0.882500   NaN
max          NaN      NaN    0.960000   NaN
```

```python
df.describe(include="number", exclude=["int64"]).round(3)
```

```
       confidence  latency_ms  cost_usd
count      32.000      31.000    32.000
mean        0.759     381.645     0.000
std         0.147     368.904     0.000
min         0.480       8.000     0.000
25%         0.635      10.000     0.000
50%         0.800     640.000     0.000
75%         0.883     705.000     0.000
max         0.960     900.000     0.001
```

Exclude the numbers to see only the text summary:

```python
df[["lang", "channel", "confidence"]].describe(exclude="number")
```

```
       lang channel
count    32      32
unique    2       3
top      en   email
freq     21      13
```

## Gotchas

- `describe` skips NaN silently. Always compare `count` with `len(df)`.
- `std` is the sample standard deviation (ddof=1).

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `percentiles` | `None` | list of percentiles between 0 and 1 (default `[.25, .5, .75]`) |
| `include` | `None` | dtypes to describe: `'all'`, a list of dtypes, or `None` (numeric only) |
| `exclude` | `None` | dtypes to leave out |
