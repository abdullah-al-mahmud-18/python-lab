# `pandas.crosstab`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.crosstab.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Counts how often each combination of two (or more) factors occurs, as a table. With `values` + `aggfunc`, it aggregates instead of counting.

**Where you'll use it in the ladder:** **The confusion matrix** (gold × pred) for every classifier you build (S1, S5, S22, S23, S33), plus judge-vs-human agreement tables for Cohen's κ (S11).

**Returns:** A `DataFrame`.

```python
pandas.crosstab(
    index,
    columns,
    values=None,
    rownames=None,
    colnames=None,
    aggfunc=None,
    margins=False,
    margins_name='All',
    dropna=True,
    normalize=False,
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

## 1. index / columns — the confusion matrix

```python
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d["gold"] == d["pred"])   # 30 labelled rows
```

```python
pd.crosstab(lab["gold"], lab["pred"])
```

```
pred       account  billing  delivery  technical
gold                                            
account          7        0         0          1
billing          0        9         1          1
delivery         0        1         5          0
technical        1        1         0          3
```

The diagonal holds correct predictions; everything off it is an error. Rows = truth, columns = prediction. Example: 1 `technical` ticket was predicted `account`.

Lists of Series give hierarchical rows: a confusion matrix per model:

```python
pd.crosstab([lab["model"], lab["gold"]], lab["pred"])
```

```
pred             account  billing  delivery  technical
model gold                                            
llm   account          5        0         0          0
      billing          0        4         0          0
      delivery         0        1         3          0
      technical        1        0         0          2
tfidf account          2        0         0          1
      billing          0        5         1          1
      delivery         0        0         2          0
      technical        0        1         0          1
```

## 2. rownames / colnames — label the axes

```python
pd.crosstab(lab["gold"], lab["pred"], rownames=["true"], colnames=["predicted"])
```

```
predicted  account  billing  delivery  technical
true                                            
account          7        0         0          1
billing          0        9         1          1
delivery         0        1         5          0
technical        1        1         0          3
```

## 3. margins / margins_name — totals

```python
pd.crosstab(lab["gold"], lab["pred"], margins=True, margins_name="total")
```

```
pred       account  billing  delivery  technical  total
gold                                                   
account          7        0         0          1      8
billing          0        9         1          1     11
delivery         0        1         5          0      6
technical        1        1         0          3      5
total            8       11         6          5     30
```

Row totals = support per class (how many of each true label); column totals = how often each label was predicted.

## 4. normalize — rates instead of counts

`'index'`: each row sums to 1. The diagonal is then the **recall** per class:

```python
pd.crosstab(lab["gold"], lab["pred"], normalize="index").round(2)
```

```
pred       account  billing  delivery  technical
gold                                            
account       0.88     0.00      0.00       0.12
billing       0.00     0.82      0.09       0.09
delivery      0.00     0.17      0.83       0.00
technical     0.20     0.20      0.00       0.60
```

`'columns'`: each column sums to 1. The diagonal is the **precision** per class:

```python
pd.crosstab(lab["gold"], lab["pred"], normalize="columns").round(2)
```

```
pred       account  billing  delivery  technical
gold                                            
account       0.88     0.00      0.00        0.2
billing       0.00     0.82      0.17        0.2
delivery      0.00     0.09      0.83        0.0
technical     0.12     0.09      0.00        0.6
```

`True` / `'all'`: everything sums to 1, so the diagonal sum is accuracy:

```python
cm = pd.crosstab(lab["gold"], lab["pred"], normalize="all")
round(float(np.trace(cm.values)), 3)
```

```
0.8
```

From the counts you can compute macro-F1 by hand, a good check of the S1 "metrics written yourself" task:

```python
c = pd.crosstab(lab["gold"], lab["pred"])
tp = np.diag(c)
prec = tp / c.sum(axis=0).values
rec = tp / c.sum(axis=1).values
f1 = 2 * prec * rec / (prec + rec)
pd.DataFrame({"precision": prec, "recall": rec, "f1": f1}, index=c.index).round(3).assign(macro_f1=round(f1.mean(), 3))
```

```
           precision  recall     f1  macro_f1
gold                                         
account        0.875   0.875  0.875     0.782
billing        0.818   0.818  0.818     0.782
delivery       0.833   0.833  0.833     0.782
technical      0.600   0.600  0.600     0.782
```

## 5. values / aggfunc — aggregate instead of count

Mean confidence for each (gold, pred) cell. Are the mistakes made with low confidence? (They are, which is a good sign for the cascade.)

```python
pd.crosstab(lab["gold"], lab["pred"], values=lab["confidence"], aggfunc="mean").round(2)
```

```
pred       account  billing  delivery  technical
gold                                            
account       0.81      NaN       NaN       0.58
billing        NaN     0.81      0.55       0.48
delivery       NaN     0.51      0.85        NaN
technical     0.57     0.53       NaN       0.82
```

```python
pd.crosstab(lab["gold"], lab["pred"], values=lab["confidence"])
```

```
ValueError: values cannot be used without an aggfunc.
```

## 6. dropna — all-NaN columns

Including the 2 unlabelled rows as their own row, by filling `gold` with a placeholder:

```python
pd.crosstab(df["gold"].fillna("?"), df["pred"])
```

```
pred       account  billing  delivery  technical
gold                                            
?                0        0         1          1
account          7        0         0          1
billing          0        9         1          1
delivery         0        1         5          0
technical        1        1         0          3
```

`dropna` matters with `values`. Column `q` below has only a NaN value, so all its cells are NaN. `dropna=True` (default) removes such all-NaN columns; `False` keeps them:

```python
x = pd.DataFrame({"a": ["x", "y", "y"], "b": ["p", "p", "q"], "v": [1.0, 2.0, np.nan]})
print(pd.crosstab(x["a"], x["b"], values=x["v"], aggfunc="mean"))
print(pd.crosstab(x["a"], x["b"], values=x["v"], aggfunc="mean", dropna=False))
```

```
b    p
a     
x  1.0
y  2.0
b    p   q
a         
x  1.0 NaN
y  2.0 NaN
```

## 7. Agreement between two annotators (S11)

The same tool gives the judge-vs-human agreement table. Here a fake "judge" disagrees with gold on 4 of 30 rows (it says `billing`). Cohen's κ comes straight from the normalized table: observed agreement `po` minus chance agreement `pe`:

```python
judge = lab["gold"].copy()
judge[judge[judge != "billing"].index[:4]] = "billing"
print("disagreements:", (judge != lab["gold"]).sum())
t = pd.crosstab(lab["gold"], judge, normalize="all")
po = np.trace(t.values)
pe = (t.sum(axis=1).values * t.sum(axis=0).values).sum()
print("raw agreement", round(po, 3), " kappa", round((po - pe) / (1 - pe), 3))
```

```
disagreements: 4
raw agreement 0.867  kappa 0.812
```

Raw agreement 0.867, but κ is lower because some agreement would happen by chance. S11's "κ = 0.45" question is about exactly this gap.

## Gotchas

- `crosstab` takes Series/arrays, not column names. For column names on a DataFrame, use `pivot_table` or `df.value_counts([...]).unstack()`.
- Missing classes don't show up as rows or columns. Use Categorical inputs to force a full square matrix.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `index` | required | values for the rows (Series/array, or a list of them) |
| `columns` | required | values for the columns (Series/array, or a list of them) |
| `values` | `None` | values to aggregate (needs `aggfunc`) |
| `rownames` | `None` | names for the row levels |
| `colnames` | `None` | names for the column levels |
| `aggfunc` | `None` | aggregation for `values` (e.g. `'mean'`); requires `values` |
| `margins` | `False` | add row/column totals |
| `margins_name` | `'All'` | label of the totals row/column (default `'All'`) |
| `dropna` | `True` | drop columns whose entries are all NaN |
| `normalize` | `False` | `True`/`'all'`, `'index'` (rows sum to 1), `'columns'` (columns sum to 1) |
