# `DataFrame.groupby`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Splits rows into groups by a key (column, function, array, index level) so you can compute something per group: split → apply → combine.

**Where you'll use it in the ladder:** Every per-slice metric: accuracy per model, per language, per channel (S5 eval stats, S11 RAG eval, S17 agent reliability), cost per tenant (S20), and latency per backend (S25).

**Returns:** A `DataFrameGroupBy` object. Nothing is computed until you call `.sum()`, `.mean()`, `.agg()`, `.transform()`, `.apply()`, `.size()` and so on.

```python
DataFrame.groupby(
    by=None,
    level=None,
    *,
    as_index=True,
    sort=True,
    group_keys=True,
    observed=True,
    dropna=True,
)
```

Most examples use `lab`, the labelled rows plus a boolean `correct` column. The mean of `correct` is accuracy.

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

## 1. by — what defines a group

```python
lab = df[df["gold"].notna()].assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows
```

**A column label.** Accuracy per model:

```python
lab.groupby("model")["correct"].mean()
```

```
model
llm      0.875000
tfidf    0.714286
Name: correct, dtype: float64
```

**A list of labels**: one group per combination, so the result has a MultiIndex:

```python
lab.groupby(["model", "lang"])["correct"].agg(["mean", "size"])
```

```
                    mean  size
model lang                    
llm   banglish  0.888889     9
      en        0.857143     7
tfidf banglish  0.000000     2
      en        0.833333    12
```

**A function**, called on each *index label*. Here the index is `ticket_id`, and the function buckets tickets into early and late IDs:

```python
lab.set_index("ticket_id").groupby(lambda tid: "T001-T015" if tid <= "T015" else "T016-T030")["correct"].mean()
```

```
ticket_id
T001-T015    0.823529
T016-T030    0.769231
Name: correct, dtype: float64
```

**A dict**, mapping index labels to groups. Only the listed labels are kept:

```python
lab.groupby({0: "first", 1: "first", 2: "second", 3: "second"})["correct"].size()
```

```
first     2
second    2
Name: correct, dtype: int64
```

**A Series or array** of the same length. It doesn't have to be a column of the frame, so you can group by something computed on the fly:

```python
conf_bucket = (lab["confidence"] >= 0.7).map({True: "conf>=0.7", False: "conf<0.7"}).rename("bucket")
lab.groupby(conf_bucket)["correct"].agg(["mean", "size"])
```

```
           mean  size
bucket               
conf<0.7    0.4    10
conf>=0.7   1.0    20
```

That's the core of a confidence-threshold decision for the S3 cascade: low-confidence predictions are much less accurate.

**A `pd.Grouper`**, mostly for time. Here, tickets per day:

```python
t = df.assign(created_at=pd.to_datetime(df["created_at"]))
t.groupby(pd.Grouper(key="created_at", freq="D"))["ticket_id"].count().head(4)
```

```
created_at
2026-11-01    3
2026-11-02    3
2026-11-03    4
2026-11-04    3
Freq: D, Name: ticket_id, dtype: int64
```

**A tuple is one key**, not several. Use a list for several keys.

## 2. level — group by index level

```python
m = lab.set_index(["model", "lang"])
m.groupby(level="lang")["correct"].mean()
```

```
lang
banglish    0.727273
en          0.842105
Name: correct, dtype: float64
```

```python
m.groupby(level=[0, 1])["correct"].size()
```

```
model  lang    
llm    banglish     9
       en           7
tfidf  banglish     2
       en          12
Name: correct, dtype: int64
```

```python
m.groupby(by="model", level=0)
```

```
<pandas.api.typing.DataFrameGroupBy object at 0x7fe86b04b7a0>
```

## 3. as_index — keys in the index or as columns

`as_index=False` gives SQL-style output, ready for `merge`, `to_csv` or `to_markdown`:

```python
lab.groupby("model", as_index=False)["correct"].mean()
```

```
   model   correct
0    llm  0.875000
1  tfidf  0.714286
```

```python
lab.groupby(["model", "lang"], as_index=False).agg(acc=("correct", "mean"), n=("correct", "size"))
```

```
   model      lang       acc   n
0    llm  banglish  0.888889   9
1    llm        en  0.857143   7
2  tfidf  banglish  0.000000   2
3  tfidf        en  0.833333  12
```

## 4. sort — order of the groups

```python
df.groupby("channel")["ticket_id"].count()
```

```
channel
chat        11
email       13
facebook     8
Name: ticket_id, dtype: int64
```

`sort=False` keeps the order of first appearance (email first, because T001 is an email):

```python
df.groupby("channel", sort=False)["ticket_id"].count()
```

```
channel
email       13
chat        11
facebook     8
Name: ticket_id, dtype: int64
```

## 5. group_keys — keys in `apply` results

This only matters for `.apply()`. Example: the 2 least-confident predictions per model.

```python
lab.groupby("model", group_keys=True)[["ticket_id", "confidence"]].apply(lambda g: g.nsmallest(2, "confidence"))
```

```
         ticket_id  confidence
model                         
llm   14      T014        0.51
      28      T027        0.57
tfidf 11      T011        0.48
      25      T024        0.53
```

```python
lab.groupby("model", group_keys=False)[["ticket_id", "confidence"]].apply(lambda g: g.nsmallest(2, "confidence"))
```

```
   ticket_id  confidence
14      T014        0.51
28      T027        0.57
11      T011        0.48
25      T024        0.53
```

## 6. observed — unused categories

With a Categorical key, a category can exist with no rows, like a label you haven't seen yet. `observed=False` lists it anyway; that's useful for per-class reports that must show every class:

```python
c = lab.assign(gold=pd.Categorical(lab["gold"], categories=["account", "billing", "delivery", "technical", "returns"]))
c.groupby("gold")["correct"].agg(["mean", "size"])
```

```
               mean  size
gold                     
account    0.875000     8
billing    0.818182    11
delivery   0.833333     6
technical  0.600000     5
```

```python
c.groupby("gold", observed=False)["correct"].agg(["mean", "size"])
```

```
               mean  size
gold                     
account    0.875000     8
billing    0.818182    11
delivery   0.833333     6
technical  0.600000     5
returns         NaN     0
```

## 7. dropna — missing keys

`gold` has 2 NaN values. By default those rows silently disappear from grouped results:

```python
df.groupby("gold")["ticket_id"].count()
```

```
gold
account       8
billing      11
delivery      6
technical     5
Name: ticket_id, dtype: int64
```

```python
df.groupby("gold", dropna=False)["ticket_id"].count()
```

```
gold
account       8
billing      11
delivery      6
technical     5
NaN           2
Name: ticket_id, dtype: int64
```

30 vs 32 rows: if you divide by `len(df)` later, the totals won't add up. Decide explicitly.

## 8. What you can call on a GroupBy

```python
g = lab.groupby("model")
print(g.size())                            # rows per group
print(g.ngroups, list(g.groups))           # number + names of groups
print(g.get_group("tfidf")[["ticket_id", "correct"]].head(2))
```

```
model
llm      16
tfidf    14
dtype: int64
2 ['llm', 'tfidf']
  ticket_id  correct
0      T001     True
3      T004     True
```

`size()` counts rows; `count()` counts **non-null** values per column, so they differ when there's missing data:

```python
df.groupby("model")[["latency_ms", "gold"]].count()
```

```
       latency_ms  gold
model                  
llm            16    16
tfidf          15    14
```

Iterating gives `(key, sub-frame)` pairs. It's fine for printing, but slow for computing; prefer `agg`/`transform`:

```python
for model, sub in lab.groupby("model"):
    print(model, len(sub), round(sub["correct"].mean(), 3))
```

```
llm 16 0.875
tfidf 14 0.714
```

## Gotchas

- `df.groupby('k').mean()` fails if there are text columns. Select the numeric columns first: `df.groupby('k')[['a', 'b']].mean()`.
- Grouped `apply` in pandas 3 excludes the grouping columns from what your function sees.
- For many aggregations with nice names, use named aggregation: `.agg(acc=('correct', 'mean'))` (file 13).

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `by` | `None` | column label(s), function, dict, Series/array, or `pd.Grouper` |
| `level` | `None` | group by MultiIndex level(s) (don't combine with `by`) |
| `as_index` | `True` | `True` keys become the index · `False` keys stay as columns (SQL-style) |
| `sort` | `True` | sort the group keys |
| `group_keys` | `True` | add group keys to the index of `.apply()` results |
| `observed` | `True` | Categorical keys: show only categories that occur (default `True` since 3.0) |
| `dropna` | `True` | `True` drops rows whose key is NaN · `False` makes NaN its own group |
