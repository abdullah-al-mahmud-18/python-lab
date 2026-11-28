# `DataFrame.iloc`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.iloc.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Selects (or sets) rows and columns **by integer position** (0 = first), ignoring the labels.

**Where you'll use it in the ladder:** Taking the first/last k rows after sorting, positional train/test splits, and grabbing a single cell in tests.

**Returns:** A scalar, `Series` or `DataFrame`, depending on the selection.

```python
df.iloc[row_positions]
df.iloc[row_positions, column_positions]
df.iloc[row_positions, column_positions] = value
```

`iloc` is an indexer like `loc`, so there are no keyword parameters; each section is one accepted input form. The rule to remember: **`loc` = labels, `iloc` = positions.**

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

## 1. A single position

```python
df.iloc[0]
```

```
ticket_id                                   T001
created_at                      2026-11-01 09:12
channel                                    email
lang                                          en
text          Refund not received for order 1043
gold                                     billing
pred                                     billing
confidence                                  0.92
model                                      tfidf
latency_ms                                  12.0
tokens                                         0
cost_usd                                     0.0
tags                               refund|urgent
Name: 0, dtype: object
```

```python
df.iloc[-1][['ticket_id', 'text']]     # last row
```

```
ticket_id                           T030
text         Tracking number not working
Name: 31, dtype: object
```

Out-of-range positions raise `IndexError`:

```python
df.iloc[100]
```

```
IndexError: single positional indexer is out-of-bounds
```

## 2. A list of positions

```python
df.iloc[[0, 5, 11], [0, 5, 6]]
```

```
   ticket_id     gold       pred
0       T001  billing    billing
5       T006  billing   delivery
11      T011  billing  technical
```

Positions are counted after any filtering. Here, the 2nd row **of the filtered frame**:

```python
df[df['model'] == 'llm'].iloc[[1], [0, 8]]
```

```
  ticket_id model
2      T003   llm
```

## 3. A slice — end excluded

```python
df.iloc[:3, :4]
```

```
  ticket_id        created_at   channel      lang
0      T001  2026-11-01 09:12     email        en
1      T002  2026-11-01 10:05      chat  banglish
2      T003  2026-11-01 14:40  facebook  banglish
```

```python
df.iloc[-3:, [0, 6]]                 # last 3 rows
```

```
   ticket_id       pred
29      T028    billing
30      T029    account
31      T030  technical
```

```python
df.iloc[::8, [0]]                    # every 8th row
```

```
   ticket_id
0       T001
8       T008
16      T015
24      T023
```

Out-of-range slices are clipped, with no error (unlike a single position):

```python
df.iloc[30:100, [0]]
```

```
   ticket_id
30      T029
31      T030
```

## 4. Why iloc ≠ loc after filtering

Filtering keeps the original labels, so labels and positions stop matching:

```python
w = df[df["confidence"] < 0.6]
print(w.index.tolist())
print(w.iloc[0]["ticket_id"], "← position 0")
print(w.loc[5]["ticket_id"], "← label 5")
```

```
[5, 11, 14, 17, 25, 28]
T006 ← position 0
T006 ← label 5
```

```python
w.loc[0]
```

```
KeyError: 0
```

## 5. A boolean array

A NumPy array or list of booleans always works:

```python
df.iloc[(df['confidence'] > 0.93).to_numpy(), [0, 7]]
```

```
   ticket_id  confidence
4       T005        0.95
16      T015        0.94
29      T028        0.96
```

A boolean **Series** is accepted only when the index is integer-based, as with the default `RangeIndex`. With a label index such as `ticket_id` it raises, so add `.to_numpy()` and stop worrying about it:

```python
t = df.set_index('ticket_id')
t.iloc[t['confidence'] > 0.93]
```

```
ValueError: iLocation based boolean indexing cannot use an indexable as a mask
```

```python
t.iloc[(t['confidence'] > 0.93).to_numpy(), [6]]
```

```
           confidence
ticket_id            
T005             0.95
T015             0.94
T028             0.96
```

## 6. A callable

```python
df.sort_values('latency_ms', ascending=False).iloc[lambda d: [0, 1], [0, 9]]
```

```
   ticket_id  latency_ms
14      T014       900.0
9       T009       820.0
```

## 7. Positional train / test split

Shuffle once with a fixed seed, then cut by position:

```python
shuffled = df.sample(frac=1, random_state=42)
cut = int(len(shuffled) * 0.8)
train, test = shuffled.iloc[:cut], shuffled.iloc[cut:]
len(train), len(test)
```

```
(25, 7)
```

This split is leaky: T007 is duplicated, and T015 appears twice. Deduplicate (file 20) or split by `ticket_id` before splitting, or the same ticket can land in both sets.

## 8. Setting values

```python
d = df.copy()
d.iloc[0, d.columns.get_loc("gold")] = "refund"
d.iloc[:2, [0, 5]]
```

```
  ticket_id      gold
0      T001    refund
1      T002  delivery
```

`d.columns.get_loc(name)` turns a column name into its position, so you don't hard-code numbers.

## Gotchas

- `df.iloc[:3]` is 3 rows; `df.loc[:3]` is 4 rows on a 0-based integer index.
- Scalar access is faster with `df.iat[i, j]` (positions) or `df.at[label, col]` (labels).

## Quick reference

| Input | Meaning |
|---|---|
| `int` | one position (negative counts from the end) |
| `list of ints` | several positions, in your order |
| `slice a:b` | position range, **end excluded** (like Python lists) |
| `boolean array` | NumPy array / list of `True`/`False` (**not** a Series) |
| `callable` | a function of the DataFrame returning any of the above |
| `row, col tuple` | rows and columns at once |
| `assignment` | `df.iloc[i, j] = value` sets values |
