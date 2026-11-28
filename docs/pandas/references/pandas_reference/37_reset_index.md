# `DataFrame.reset_index`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.reset_index.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Moves the index back into normal column(s) and gives a fresh 0…n−1 index, or just discards the old index with `drop=True`.

**Where you'll use it in the ladder:** Right after `groupby(...).agg(...)` to get a flat table for `merge`/`to_csv`/`to_markdown`, and after filters or sorts to renumber rows (S5, S11, S25 result tables).

**Returns:** A new `DataFrame` (or `None` with the deprecated `inplace=True`).

```python
DataFrame.reset_index(
    level=None,
    *,
    drop=False,
    inplace=<no_default>,
    col_level=0,
    col_fill='',
    allow_duplicates=False,
    names=None,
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

## 1. Default — index becomes a column

```python
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows
```

```python
g = lab.groupby(["model", "lang"])[["correct"]].mean().round(3)
print(g)
g.reset_index()
```

```
                correct
model lang             
llm   banglish    0.889
      en          0.857
tfidf banglish    0.000
      en          0.833
   model      lang  correct
0    llm  banglish    0.889
1    llm        en    0.857
2  tfidf  banglish    0.000
3  tfidf        en    0.833
```

A **Series** has `reset_index` too (it returns a DataFrame), but it takes `name=` for the values column instead of `names=`:

```python
lab.groupby("model")["correct"].mean().reset_index(name="accuracy")
```

```
   model  accuracy
0    llm  0.875000
1  tfidf  0.714286
```

## 2. drop — discard the old index

After filtering, the index has gaps. `drop=True` renumbers without adding an `index` column:

```python
lab.sort_values("confidence").head(3)[["ticket_id", "confidence"]].reset_index(drop=True)
```

```
  ticket_id  confidence
0      T011        0.48
1      T014        0.51
2      T024        0.53
```

```python
lab.sort_values("confidence").head(2)[["ticket_id"]].reset_index()
```

```
   index ticket_id
0     11      T011
1     14      T014
```

## 3. level — reset only some levels

```python
g.reset_index(level="lang")
```

```
           lang  correct
model                   
llm    banglish    0.889
llm          en    0.857
tfidf  banglish    0.000
tfidf        en    0.833
```

## 4. names — rename while resetting

```python
g.reset_index(names=["model_name", "language"]).head(2)
```

```
  model_name  language  correct
0        llm  banglish    0.889
1        llm        en    0.857
```

## 5. allow_duplicates — name clashes

If a column with the index's name already exists, resetting fails, unless you allow the duplicate (which is rarely a good idea):

```python
t = lab.set_index("model", drop=False)[["model", "correct"]]
t.reset_index()
```

```
ValueError: cannot insert model, already exists
```

```python
t.reset_index(allow_duplicates=True).columns.tolist()
```

```
['model', 'model', 'correct']
```

## 6. col_level / col_fill — MultiIndex columns

After an `agg` with lists, columns have two levels. `col_level` and `col_fill` decide where the index name goes:

```python
m = lab.groupby("model").agg({"confidence": ["mean", "max"]}).round(2)
print(m.reset_index().columns.tolist())
print(m.reset_index(col_level=1).columns.tolist())
print(m.reset_index(col_level=1, col_fill="key").columns.tolist())
```

```
[('model', ''), ('confidence', 'mean'), ('confidence', 'max')]
[('', 'model'), ('confidence', 'mean'), ('confidence', 'max')]
[('key', 'model'), ('confidence', 'mean'), ('confidence', 'max')]
```

Often simpler: flatten the column names first with `m.columns = ['_'.join(c) for c in m.columns]`.

## 7. inplace — deprecated

```python
d = g.copy()
d.reset_index(inplace=True)
d.columns.tolist()
```

```
['model', 'lang', 'correct']
Pandas4Warning: The inplace keyword in DataFrame.reset_index is deprecated and will be removed in a future version (PDEP-8).
```

## Gotchas

- `groupby(..., as_index=False)` avoids needing `reset_index` at all.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `level` | `None` | only reset these index level(s) (MultiIndex) |
| `drop` | `False` | `True` = discard the index instead of turning it into a column |
| `inplace` | `<no_default>` | **deprecated in 3.1** — reassign instead |
| `col_level` | `0` | with MultiIndex columns: which column level gets the index names |
| `col_fill` | `''` | with MultiIndex columns: how to fill the other column levels |
| `allow_duplicates` | `False` | allow the new column to have the same name as an existing one |
| `names` | `None` | new name(s) for the column(s) created from the index |
