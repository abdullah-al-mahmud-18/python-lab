# `DataFrame.pivot_table`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pivot_table.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Builds a spreadsheet-style summary table: rows × columns, each cell an aggregate of `values`.

**Where you'll use it in the ladder:** Ablation and benchmark tables: accuracy by model × language (S5), success rate by agent pattern × task type (S14), tokens/sec by engine × concurrency (S25).

**Returns:** A `DataFrame`.

```python
DataFrame.pivot_table(
    values=None,
    index=None,
    columns=None,
    aggfunc='mean',
    fill_value=None,
    margins=False,
    dropna=True,
    margins_name='All',
    observed=True,
    sort=True,
    **kwargs,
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

## 1. values / index / columns — the basic table

```python
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows
```

Accuracy (mean of `correct`) by model × language:

```python
lab.pivot_table(values="correct", index="model", columns="lang").round(3)
```

```
lang   banglish     en
model                 
llm       0.889  0.857
tfidf     0.000  0.833
```

The tf-idf baseline gets 0 of 2 Banglish tickets right. That's the case for routing Banglish to the LLM.

## 2. aggfunc — what goes in each cell

```python
lab.pivot_table(values="correct", index="model", columns="lang", aggfunc="size")
```

```
lang   banglish  en
model              
llm           9   7
tfidf         2  12
```

Several functions give a column level per function:

```python
lab.pivot_table(values="correct", index="model", columns="lang", aggfunc=["mean", "size"]).round(2)
```

```
          mean           size    
lang  banglish    en banglish  en
model                            
llm       0.89  0.86        9   7
tfidf     0.00  0.83        2  12
```

A dict sets a function per value column:

```python
df.pivot_table(index="model", values=["latency_ms", "cost_usd"], aggfunc={"latency_ms": "median", "cost_usd": "sum"})
```

```
       cost_usd  latency_ms
model                      
llm     0.00784       705.0
tfidf   0.00000        10.0
```

## 3. **kwargs — arguments for aggfunc

Extra keywords go to `aggfunc`. Here: p95 latency by model and channel:

```python
def pct(s, q):
    return s.quantile(q)
df.pivot_table(values="latency_ms", index="model", columns="channel", aggfunc=pct, q=0.95).round(0)
```

```
channel   chat  email  facebook
model                          
llm      798.0  790.0     880.0
tfidf     12.0   12.0      10.0
```

## 4. fill_value — empty cells

```python
lab.pivot_table(values="ticket_id", index="gold", columns="channel", aggfunc="count")
```

```
channel    chat  email  facebook
gold                            
account     3.0    4.0       1.0
billing     3.0    4.0       4.0
delivery    1.0    3.0       2.0
technical   4.0    1.0       NaN
```

```python
lab[lab["model"] == "tfidf"].pivot_table(values="ticket_id", index="gold", columns="lang", aggfunc="count", fill_value=0)
```

```
lang       banglish  en
gold                   
account           0   3
billing           2   5
delivery          0   2
technical         0   2
```

## 5. margins / margins_name — totals

The margin is computed on the underlying rows, not by averaging the cells, so it's the overall accuracy (24/30 = 0.8):

```python
lab.pivot_table(values="correct", index="model", columns="lang", margins=True, margins_name="overall").round(3)
```

```
lang     banglish     en  overall
model                            
llm         0.889  0.857    0.875
tfidf       0.000  0.833    0.714
overall     0.727  0.842    0.800
```

## 6. dropna — NaN keys and all-NaN columns

With the unlabelled rows included, a NaN `gold` key is dropped by default:

```python
df.pivot_table(values="confidence", index="gold", columns="model", aggfunc="count")
```

```
model      llm  tfidf
gold                 
account      5      3
billing      4      7
delivery     4      2
technical    3      2
```

```python
df.pivot_table(values="confidence", index="gold", columns="model", aggfunc="count", dropna=False)
```

```
model      llm  tfidf
gold                 
account      5      3
billing      4      7
delivery     4      2
technical    3      2
NaN          1      1
```

## 7. observed — Categorical keys

`returns` is a category with no rows. It shows up only with `observed=False`:

```python
c = lab.assign(gold=pd.Categorical(lab["gold"], categories=["account", "billing", "delivery", "technical", "returns"]))
print(c.pivot_table(values="ticket_id", index="gold", aggfunc="count"))
print(c.pivot_table(values="ticket_id", index="gold", aggfunc="count", observed=False))
```

```
           ticket_id
gold                
account            8
billing           11
delivery           6
technical          5
           ticket_id
gold                
account            8
billing           11
delivery           6
technical          5
returns            0
```

With `aggfunc='mean'` the empty category would be NaN, and `dropna=True` then removes it again. Counts (`'count'`, `'sum'`) keep it as 0. In pandas 3.1.1, `aggfunc='size'` with `observed=False` and no `columns` raises an `AttributeError`, which looks like a bug; use `'count'` on a column, as above:

```python
c.pivot_table(values="correct", index="gold", aggfunc="size", observed=False)
```

```
AttributeError: 'Series' object has no attribute 'columns'
```

## 8. sort — key order

```python
df.pivot_table(values="confidence", index="channel", aggfunc="mean", sort=False).round(3)
```

```
          confidence
channel             
email          0.867
chat           0.695
facebook       0.674
```

## Gotchas

- `pivot_table` aggregates duplicates; `pivot` (without `_table`) only reshapes and raises on duplicates.
- The default `aggfunc` is the mean. If you wanted counts, say so (`'size'` or `'count'`).

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `values` | `None` | column(s) to aggregate |
| `index` | `None` | column(s) for the rows |
| `columns` | `None` | column(s) for the columns |
| `aggfunc` | `'mean'` | function, string, list, or `{column: func}` (default `'mean'`) |
| `fill_value` | `None` | value for empty cells |
| `margins` | `False` | add `All` row/column totals |
| `dropna` | `True` | drop columns whose entries are all NaN; also exclude NaN keys |
| `margins_name` | `'All'` | label for the totals |
| `observed` | `True` | Categorical groupers: only observed categories (default `True`) |
| `sort` | `True` | sort the result keys |
| `**kwargs` | — | keyword arguments passed to `aggfunc` |
