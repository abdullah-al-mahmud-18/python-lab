# `DataFrame.melt`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.melt.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Reshapes a **wide** table (one column per metric/model) into a **long** table (one row per observation): the opposite of `pivot_table`.

**Where you'll use it in the ladder:** Benchmark and ablation tables: wide is good for a README, long is what plotting libraries and `groupby` want (S14, S25, S31 leaderboards).

**Returns:** A long-format `DataFrame`.

```python
DataFrame.melt(
    id_vars=None,
    value_vars=None,
    var_name=None,
    value_name='value',
    col_level=None,
    ignore_index=True,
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

## 1. id_vars / value_vars — what stays, what unpivots

```python
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows
```

```python
wide = lab.pivot_table(values="correct", index="lang", columns="model").round(3).reset_index()
wide
```

```
model      lang    llm  tfidf
0      banglish  0.889  0.000
1            en  0.857  0.833
```

```python
wide.melt(id_vars="lang", value_vars=["llm", "tfidf"])
```

```
       lang  model  value
0  banglish    llm  0.889
1        en    llm  0.857
2  banglish  tfidf  0.000
3        en  tfidf  0.833
```

Leaving out `value_vars` unpivots every other column:

```python
df[["ticket_id", "confidence", "latency_ms"]].head(2).melt(id_vars="ticket_id")
```

```
  ticket_id    variable   value
0      T001  confidence    0.92
1      T002  confidence    0.81
2      T001  latency_ms   12.00
3      T002  latency_ms  640.00
```

## 2. var_name / value_name — name the new columns

```python
wide.melt(id_vars="lang", var_name="model", value_name="accuracy")
```

```
       lang  model  accuracy
0  banglish    llm     0.889
1        en    llm     0.857
2  banglish  tfidf     0.000
3        en  tfidf     0.833
```

The long form is easy to aggregate and to plot (one line per model):

```python
wide.melt(id_vars="lang", var_name="model", value_name="accuracy").groupby("model")["accuracy"].mean().round(3)
```

```
model
llm      0.873
tfidf    0.416
Name: accuracy, dtype: float64
```

## 3. ignore_index — keep the original index

```python
df[["ticket_id", "confidence", "tokens"]].head(2).melt(id_vars="ticket_id", ignore_index=False)
```

```
  ticket_id    variable   value
0      T001  confidence    0.92
1      T002  confidence    0.81
0      T001      tokens    0.00
1      T002      tokens  210.00
```

## 4. col_level — MultiIndex columns

```python
m = lab.groupby("model").agg({"confidence": ["mean", "max"]}).round(2)
print(m)
m.melt(col_level=1)
```

```
      confidence      
            mean   max
model                 
llm         0.75  0.94
tfidf       0.78  0.96
  variable  value
0     mean   0.75
1     mean   0.78
2      max   0.94
3      max   0.96
```

## Gotchas

- `melt` → long; `pivot_table` / `pivot` → wide. A round trip should give back the original table, which is a good test.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `id_vars` | `None` | column(s) that identify a row (kept as they are) |
| `value_vars` | `None` | columns to unpivot (default: all except `id_vars`) |
| `var_name` | `None` | name of the new column holding the old column names |
| `value_name` | `'value'` | name of the new column holding the values |
| `col_level` | `None` | for MultiIndex columns: which level to melt |
| `ignore_index` | `True` | `True` new 0…n−1 index · `False` keep the original index (repeated) |
