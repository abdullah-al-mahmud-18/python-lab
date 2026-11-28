# `Series.isin`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.Series.isin.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Returns a boolean Series: `True` where each value is in the given set of values. It's the pandas version of SQL `IN (…)`.

**Where you'll use it in the ladder:** Filtering to a slice ("only billing and delivery"), keeping tickets that are in the golden set, excluding contaminated IDs (S32).

**Returns:** A boolean `Series` with the same index.

```python
Series.isin(values)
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

## 1. values — the allowed set

```python
df[df["pred"].isin(["billing", "delivery"])]["pred"].value_counts()
```

```
pred
billing     11
delivery     7
Name: count, dtype: int64
```

Negate with `~`: everything **not** in the set:

```python
df[~df["channel"].isin({"email", "chat"})]["channel"].unique()
```

```
<ArrowStringArray>
['facebook']
Length: 1, dtype: str
```

Another column as the set: tickets whose ID is in a reviewed list (e.g. a golden-set file):

```python
reviewed = pd.Series(["T001", "T006", "T011", "T999"])
df[df["ticket_id"].isin(reviewed)][["ticket_id", "gold"]]
```

```
   ticket_id     gold
0       T001  billing
5       T006  billing
11      T011  billing
```

Set difference: which reviewed IDs are **not** in the data at all?

```python
reviewed[~reviewed.isin(df["ticket_id"])]
```

```
3    T999
dtype: str
```

## 2. NaN and types

`isin` matches NaN if NaN is in the values:

```python
df["gold"].isin([np.nan]).sum()
```

```
2
```

Types must match: the string `'5'` does not match the integer `5`:

```python
pd.Series([5, 6]).isin(["5"]).tolist(), pd.Series([5, 6]).isin([5]).tolist()
```

```
([False, False], [True, False])
```

## 3. DataFrame.isin — per column

On a DataFrame, a dict checks each column against its own set:

```python
df[["lang", "model"]].isin({"lang": ["banglish"], "model": ["llm"]}).all(axis=1).sum()
```

```
9
```

## Gotchas

- Passing a single string checks membership character by character in some contexts and raises in others, so always pass a list: `isin(['billing'])`.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `values` | required | list, set, tuple, Series, Index or array of allowed values |
