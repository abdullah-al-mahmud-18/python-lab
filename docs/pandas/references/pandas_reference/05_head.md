# `DataFrame.head`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.head.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Returns the first `n` rows. Its twin `tail(n)` returns the last `n`. Both only look; they never change the data.

**Where you'll use it in the ladder:** The first thing you run after every load or transform, in every Python stage, to check the columns and values are what you expect.

**Returns:** A `DataFrame` with at most `n` rows (same columns).

```python
DataFrame.head(n=5)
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

## 1. n — how many rows

```python
df[["ticket_id", "gold", "pred", "confidence", "model"]].head()
```

```
  ticket_id       gold       pred  confidence  model
0      T001    billing    billing        0.92  tfidf
1      T002   delivery   delivery        0.81    llm
2      T003    account    account        0.77    llm
3      T004  technical  technical        0.88  tfidf
4      T005    billing    billing        0.95  tfidf
```

```python
df[["ticket_id", "gold", "pred", "confidence", "model"]].head(2)
```

```
  ticket_id      gold      pred  confidence  model
0      T001   billing   billing        0.92  tfidf
1      T002  delivery  delivery        0.81    llm
```

A negative `n` returns everything **except** the last `|n|` rows. Here 32 − 29 = 3 rows:

```python
df[["ticket_id", "gold", "pred", "confidence", "model"]].head(-29)
```

```
  ticket_id      gold      pred  confidence  model
0      T001   billing   billing        0.92  tfidf
1      T002  delivery  delivery        0.81    llm
2      T003   account   account        0.77    llm
```

`n` larger than the frame just returns the whole frame, with no error:

```python
len(df.head(1000))
```

```
32
```

`tail` mirrors `head`:

```python
df[["ticket_id", "gold", "pred", "confidence", "model"]].tail(3)
```

```
   ticket_id     gold       pred  confidence  model
29      T028  billing    billing        0.96  tfidf
30      T029  account    account        0.82    llm
31      T030      NaN  technical        0.64  tfidf
```

A negative `n` in `tail` drops the **first** `|n|` rows:

```python
df.tail(-29)[['ticket_id']]
```

```
   ticket_id
29      T028
30      T029
31      T030
```

## 2. Patterns you'll actually use

Peek at a random sample instead of only the top rows, which are often sorted or atypical:

```python
df[["ticket_id", "gold", "pred", "confidence", "model"]].sample(3, random_state=0)
```

```
   ticket_id       gold       pred  confidence  model
11      T011    billing  technical        0.48  tfidf
22      T021  technical  technical        0.66    llm
10      T010   delivery   delivery        0.86  tfidf
```

Top-k after sorting. `head` is cheap because it doesn't copy the whole frame:

```python
df.sort_values('confidence')[["ticket_id", "gold", "pred", "confidence", "model"]].head(3)        # 3 least confident predictions
```

```
   ticket_id       gold       pred  confidence  model
11      T011    billing  technical        0.48  tfidf
14      T014   delivery    billing        0.51    llm
25      T024  technical    billing        0.53  tfidf
```

`head` per group: the first ticket of each language:

```python
df.groupby('lang').head(1)[['ticket_id', 'lang', 'text']]
```

```
  ticket_id      lang                                text
0      T001        en  Refund not received for order 1043
1      T002  banglish         amar parcel ekhono ashe nai
```

## Gotchas

- `head` returns a new object; with Copy-on-Write (pandas 3) changing it never changes `df`.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `n` | `5` | number of rows; negative `n` = all rows **except** the last `|n|` |
