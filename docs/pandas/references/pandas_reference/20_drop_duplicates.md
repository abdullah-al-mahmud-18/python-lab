# `DataFrame.drop_duplicates`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.drop_duplicates.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Removes repeated rows. Rows count as duplicates when their values match in the chosen columns; the index is never compared.

**Where you'll use it in the ladder:** Cleaning golden sets before evaluation (S5), deduplicating corpora before chunking or training (S10, S32: exact dedup before MinHash), and preventing train/test leakage (S22).

**Returns:** A new `DataFrame` (or `None` with the deprecated `inplace=True`).

```python
DataFrame.drop_duplicates(
    subset=None,
    *,
    keep='first',
    inplace=<no_default>,
    ignore_index=False,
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

## 1. Default — all columns

Only exact copies are removed: T007 appears twice with identical values. The two T015 rows differ (different model), so both stay:

```python
out = df.drop_duplicates()
print(len(df), "→", len(out))
df[df.duplicated(keep=False)][["ticket_id", "model", "confidence"]]
```

```
32 → 31
  ticket_id model  confidence
6      T007   llm        0.83
7      T007   llm        0.83
```

`df.duplicated()` is the companion: a boolean mask of the rows that *would* be dropped. Use it to inspect before deleting.

## 2. subset — what defines "the same"

For a gold-label table, one row per ticket is the rule, whichever model produced it:

```python
one_per_ticket = df.drop_duplicates(subset="ticket_id")
print(len(one_per_ticket))
one_per_ticket[one_per_ticket["ticket_id"] == "T015"][["ticket_id", "model"]]
```

```
30
   ticket_id  model
15      T015  tfidf
```

Same text = same ticket? Deduplicating on `text` catches copy-pasted tickets with different IDs, which is exact dedup for a corpus. Here no two IDs share a text, so the count matches the ticket-level dedup; on real support data it usually won't:

```python
len(df.drop_duplicates(subset=["text"])), len(df.drop_duplicates(subset=["text", "model"]))
```

```
(30, 31)
```

Columns must be hashable. A list column (after `str.split`) fails:

```python
df.assign(tag_list=df["tags"].str.split("|")).drop_duplicates()
```

```
TypeError: unhashable type: 'list'
```

## 3. keep — which copy survives

`'last'` keeps the latest row. If rows are in time order, that's the newest prediction, here the llm re-run of T015:

```python
df.drop_duplicates(subset="ticket_id", keep="last").query("ticket_id == 'T015'")[["ticket_id", "model", "confidence"]]
```

```
   ticket_id model  confidence
16      T015   llm        0.94
```

`False` removes **every** row whose key repeats. That's useful to see which tickets were scored exactly once:

```python
once = df.drop_duplicates(subset="ticket_id", keep=False)
len(once), sorted(set(df["ticket_id"]) - set(once["ticket_id"]))
```

```
(28, ['T007', 'T015'])
```

## 4. ignore_index — renumber

```python
df.drop_duplicates(subset="ticket_id").index[5:9].tolist()
```

```
[5, 6, 8, 9]
```

```python
df.drop_duplicates(subset="ticket_id", ignore_index=True).index[5:9].tolist()
```

```
[5, 6, 7, 8]
```

## 5. inplace — deprecated

```python
d = df.copy()
r = d.drop_duplicates(inplace=True)
print(r, len(d))
```

```
None 31
Pandas4Warning: The inplace keyword in DataFrame.drop_duplicates is deprecated and will be removed in a future version (PDEP-8).
```

Use `d = d.drop_duplicates()`.

## 6. Dedup before you split

A duplicate on both sides of a train/test split inflates test scores. That's leakage. Deduplicate first, or split by `ticket_id` (group-aware):

```python
shuffled = df.sample(frac=1, random_state=1)
train, test = shuffled.iloc[:24], shuffled.iloc[24:]
print("leaked ids:", sorted(set(train.ticket_id) & set(test.ticket_id)))
clean = df.drop_duplicates(subset="ticket_id").sample(frac=1, random_state=1)
train, test = clean.iloc[:24], clean.iloc[24:]
print("leaked ids:", sorted(set(train.ticket_id) & set(test.ticket_id)))
```

```
leaked ids: ['T015']
leaked ids: []
```

## Gotchas

- NaN values compare as equal for duplicate detection (unlike `NaN == NaN`).
- For near-duplicates (same text with small edits), `drop_duplicates` is not enough. That's the MinHash/LSH work in S32.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `subset` | `None` | column(s) that define a duplicate (default: all columns) |
| `keep` | `'first'` | `'first'`, `'last'`, or `False` (drop every copy) |
| `inplace` | `<no_default>` | **deprecated in 3.1** — reassign instead |
| `ignore_index` | `False` | renumber the result 0…n−1 |
