# `DataFrame.explode`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.explode.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Turns each element of a list-like cell into its own row, repeating the other columns.

**Where you'll use it in the ladder:** Tag/label statistics from multi-label data, one row per retrieved chunk or citation in RAG eval (S8, S11), and one row per tool call in agent traces (S13, S17).

**Returns:** A `DataFrame` with more rows (index labels repeat).

```python
DataFrame.explode(column, ignore_index=False)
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

## 1. column — one list column

```python
t = df.drop_duplicates(subset="ticket_id").assign(tag=lambda d: d["tags"].str.split("|"))
e = t.explode("tag")
print(len(t), "tickets →", len(e), "ticket-tag rows")
e[["ticket_id", "tag"]].head(5)
```

```
30 tickets → 41 ticket-tag rows
  ticket_id     tag
0      T001  refund
0      T001  urgent
1      T002    late
2      T003   login
3      T004   crash
```

Now tag statistics are a one-liner. Which tags appear most, and how accurate is the model on each?

```python
e.dropna(subset=["gold"]).assign(correct=lambda d: d.gold == d.pred).groupby("tag")["correct"].agg(n="size", acc="mean").sort_values("n", ascending=False).head(6).round(2)
```

```
         n   acc
tag             
login    6  0.67
app      5  1.00
refund   4  1.00
late     4  1.00
urgent   4  1.00
pricing  3  0.67
```

Missing values and empty lists both become a single row with NaN. They are not dropped:

```python
pd.DataFrame({"id": [1, 2, 3], "x": [["a", "b"], [], None]}).explode("x")
```

```
   id    x
0   1    a
0   1    b
1   2  NaN
2   3  NaN
```

## 2. column — several list columns together

RAG traces often store parallel lists: retrieved chunk IDs and their scores. Explode both at once so they stay paired:

```python
rag = pd.DataFrame({
    "question": ["refund policy?", "delivery time?"],
    "chunk_id": [["c12", "c7", "c3"], ["c40", "c41"]],
    "score":    [[0.91, 0.84, 0.55], [0.88, 0.80]],
})
rag.explode(["chunk_id", "score"])
```

```
         question chunk_id score
0  refund policy?      c12  0.91
0  refund policy?       c7  0.84
0  refund policy?       c3  0.55
1  delivery time?      c40  0.88
1  delivery time?      c41   0.8
```

If the lists' lengths don't match row by row, it raises:

```python
rag.assign(score=[[0.9], [0.8, 0.7]]).explode(["chunk_id", "score"])
```

```
ValueError: columns must have matching element counts
```

## 3. ignore_index — renumber

```python
rag.explode("chunk_id", ignore_index=True)[["question", "chunk_id"]]
```

```
         question chunk_id
0  refund policy?      c12
1  refund policy?       c7
2  refund policy?       c3
3  delivery time?      c40
4  delivery time?      c41
```

Without it, the index repeats (0, 0, 0, 1, 1). Keeping it lets you `groupby(level=0)` to go back to one row per question.

## Gotchas

- Exploded values keep `object` dtype; cast with `astype` if you need numbers (`score` above).
- Exploding several large list columns one after another multiplies rows (a Cartesian product). Explode them together.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `column` | required | column name, or list of names to explode together (their lists must have equal lengths) |
| `ignore_index` | `False` | renumber the result 0…n−1 |
