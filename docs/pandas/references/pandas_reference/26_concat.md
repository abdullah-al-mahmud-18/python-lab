# `pandas.concat`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.concat.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Stacks DataFrames/Series on top of each other (rows) or side by side (columns).

**Where you'll use it in the ladder:** Combining result files from several runs or models into one table (S5, S14 ablations, S25 benchmarks), and building a dataset from several sources (S32).

**Returns:** A `DataFrame` or `Series`.

```python
pandas.concat(
    objs,
    *,
    axis=0,
    join='outer',
    ignore_index=False,
    keys=None,
    levels=None,
    names=None,
    verify_integrity=False,
    sort=<no_default>,
    copy=<no_default>,
    union_categories=False,
)
```

Examples split `df` into pieces (per model, per run) and put them back together, as you would with per-run result files.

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

## 1. objs / axis=0 — stack rows

```python
tfidf = df[df["model"] == "tfidf"][["ticket_id", "pred", "confidence"]]
llm = df[df["model"] == "llm"][["ticket_id", "pred", "confidence"]]
both = pd.concat([tfidf, llm])
len(tfidf), len(llm), len(both)
```

```
(15, 17, 32)
```

The original row labels are kept, so they can repeat when the pieces came from different files:

```python
pd.concat([tfidf.head(2), tfidf.head(2)]).index.tolist()
```

```
[0, 3, 0, 3]
```

## 2. ignore_index — fresh 0…n−1 index

```python
pd.concat([tfidf.head(2), llm.head(2)], ignore_index=True)
```

```
  ticket_id       pred  confidence
0      T001    billing        0.92
1      T004  technical        0.88
2      T002   delivery        0.81
3      T003    account        0.77
```

## 3. keys / names — remember where each piece came from

With `keys`, the piece name becomes an outer index level. That's how you label run results:

```python
runs = pd.concat([tfidf.head(2), llm.head(2)], keys=["run-tfidf", "run-llm"], names=["run", "row"])
runs
```

```
              ticket_id       pred  confidence
run       row                                 
run-tfidf 0        T001    billing        0.92
          3        T004  technical        0.88
run-llm   1        T002   delivery        0.81
          2        T003    account        0.77
```

```python
runs.reset_index(level="run").head(3)
```

```
           run ticket_id       pred  confidence
row                                            
0    run-tfidf      T001    billing        0.92
3    run-tfidf      T004  technical        0.88
1      run-llm      T002   delivery        0.81
```

A dict does the same thing, with the dict keys as the keys:

```python
pd.concat({"tfidf": tfidf.head(1), "llm": llm.head(1)}).index.tolist()
```

```
[('tfidf', 0), ('llm', 1)]
```

## 4. levels — fix the order of the keys level

Rare: give the full set (and order) of values for the `keys` level, including values that don't appear yet:

```python
r = pd.concat([tfidf.head(1), llm.head(1)], keys=["tfidf", "llm"], levels=[["llm", "tfidf", "bert"]])
r.index.levels[0].tolist()
```

```
['llm', 'tfidf', 'bert']
```

## 5. join — what happens to columns that differ

New runs often log extra columns. `outer` (default) keeps all of them and fills the gaps with NaN; `inner` keeps only the shared ones:

```python
v1 = df[["ticket_id", "pred"]].head(2)
v2 = df[["ticket_id", "pred", "latency_ms"]].iloc[2:4]
print(pd.concat([v1, v2]))
print(pd.concat([v1, v2], join="inner"))
```

```
  ticket_id       pred  latency_ms
0      T001    billing         NaN
1      T002   delivery         NaN
2      T003    account       710.0
3      T004  technical         9.0
  ticket_id       pred
0      T001    billing
1      T002   delivery
2      T003    account
3      T004  technical
```

## 6. axis=1 — side by side

Columns are aligned on the **index**, so rows with labels missing on one side get NaN. Here we line up per-model accuracy and mean confidence:

```python
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d.gold == d.pred)
acc = lab.groupby("model")["correct"].mean().rename("accuracy")
conf = lab.groupby("model")["confidence"].mean().rename("mean_conf")
pd.concat([acc, conf], axis=1).round(3)
```

```
       accuracy  mean_conf
model                     
llm       0.875      0.749
tfidf     0.714      0.783
```

## 7. sort — column order when columns differ

```python
a = pd.DataFrame({"pred": ["billing"], "ticket_id": ["T001"]})
b = pd.DataFrame({"ticket_id": ["T002"], "model": ["llm"]})
print(pd.concat([a, b]).columns.tolist())
print(pd.concat([a, b], sort=True).columns.tolist())
```

```
['pred', 'ticket_id', 'model']
['model', 'pred', 'ticket_id']
```

## 8. verify_integrity — refuse duplicate labels

Useful when the index is meant to be a key (e.g. `ticket_id`), so that the same ticket can't sneak in twice from two files:

```python
a = df.drop_duplicates().set_index("ticket_id").loc[["T001", "T002"], ["pred"]]
b = df.drop_duplicates().set_index("ticket_id").loc[["T002", "T003"], ["pred"]]
pd.concat([a, b], verify_integrity=True)
```

```
ValueError: Indexes have overlapping values: Index(['T002'], dtype='str', name='ticket_id')
```

## 9. union_categories — Categorical columns with different categories

Two files from different runs where `pred` is categorical, each with its own categories. By default the categories don't match, so the result isn't categorical any more. `union_categories=True` (new in 3.1) keeps a categorical with the union of the categories:

```python
c1 = pd.DataFrame({"pred": pd.Categorical(["billing", "account"])})
c2 = pd.DataFrame({"pred": pd.Categorical(["delivery", "billing"])})
print(pd.concat([c1, c2])["pred"].dtype)
r = pd.concat([c1, c2], union_categories=True)["pred"]
print(r.dtype, list(r.cat.categories))
```

```
str
category ['account', 'billing', 'delivery']
```

## 10. copy — deprecated

```python
len(pd.concat([tfidf, llm], copy=False))
```

```
32
Pandas4Warning: The copy keyword is deprecated and will be removed in a future version. Copy-on-Write is active in pandas since 3.0 which utilizes a lazy copy mechanism that defers copies until necessary. Use .copy() to make an eager copy if necessary.
```

## 11. Pattern: one table from many result files

This is the most common real use: read every run's file and stack them, tagging each one by its filename:

```python
from pathlib import Path
Path("runs").mkdir(exist_ok=True)
for m, part in df.groupby("model"):
    part.to_csv(f"runs/{m}.csv", index=False)

files = sorted(Path("runs").glob("*.csv"))
allruns = pd.concat({f.stem: pd.read_csv(f) for f in files}, names=["run", None]).reset_index(level="run")
allruns.groupby("run").size()
```

```
run
llm      17
tfidf    15
dtype: int64
```

## Gotchas

- Don't concat inside a loop (`res = pd.concat([res, new])`), which copies everything each time. Collect the pieces in a list and concat once.
- Different dtypes for the same column across pieces (int in one, str in another) give an `object` column. Check `dtypes` after combining.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `objs` | required | list (or dict) of DataFrames/Series to combine |
| `axis` | `0` | `0` stack rows (default) · `1` side by side (align on index) |
| `join` | `'outer'` | `'outer'` keep all columns (default) · `'inner'` only shared columns |
| `ignore_index` | `False` | renumber the result 0…n−1 |
| `keys` | `None` | add an outer index level naming each piece |
| `levels` | `None` | explicit values (and order) for the `keys` level |
| `names` | `None` | names for the levels created by `keys` |
| `verify_integrity` | `False` | raise if the result index has duplicates |
| `sort` | `<no_default>` | sort the non-concatenation axis when it isn't aligned (`join='outer'`) |
| `copy` | `<no_default>` | **deprecated** — no effect under Copy-on-Write |
| `union_categories` | `False` | **new in 3.1**: combine differing Categorical categories instead of falling back to object/str |
