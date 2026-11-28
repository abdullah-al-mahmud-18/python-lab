# `pandas.get_dummies`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.get_dummies.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** One-hot encodes categorical columns: one 0/1 (or True/False) column per category.

**Where you'll use it in the ladder:** Adding metadata features (channel, language) next to TF-IDF features in the S1/S22 baselines, and multi-label targets from tags (with `str.get_dummies`).

**Returns:** A `DataFrame` of indicator columns (plus the untouched columns, for DataFrame input).

```python
pandas.get_dummies(
    data,
    prefix=None,
    prefix_sep='_',
    dummy_na=False,
    columns=None,
    sparse=False,
    drop_first=False,
    dtype=None,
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

## 1. data — a Series

```python
pd.get_dummies(df["channel"]).head(4)
```

```
    chat  email  facebook
0  False   True     False
1   True  False     False
2  False  False      True
3  False   True     False
```

## 2. columns / prefix / prefix_sep — on a DataFrame

By default every text column is encoded, which is a disaster for `text` and `ticket_id`. Always pass `columns`:

```python
pd.get_dummies(df[["ticket_id", "text", "lang"]]).shape
```

```
(32, 62)
```

```python
pd.get_dummies(df[["ticket_id", "channel", "lang", "confidence"]], columns=["channel", "lang"]).head(3)
```

```
  ticket_id  confidence  channel_chat  channel_email  channel_facebook  lang_banglish  lang_en
0      T001        0.92         False           True             False          False     True
1      T002        0.81          True          False             False           True    False
2      T003        0.77         False          False              True           True    False
```

```python
pd.get_dummies(df[["channel", "lang"]], prefix={"channel": "ch", "lang": "lg"}, prefix_sep=":").columns.tolist()
```

```
['ch:chat', 'ch:email', 'ch:facebook', 'lg:banglish', 'lg:en']
```

## 3. dtype — 0/1 instead of True/False

Most ML libraries want numbers:

```python
pd.get_dummies(df["lang"], dtype="int8").head(3)
```

```
   banglish  en
0         0   1
1         1   0
2         1   0
```

## 4. drop_first — avoid redundant columns

With k categories, k−1 columns carry all the information. Linear models with an intercept need this to avoid perfect collinearity:

```python
pd.get_dummies(df["channel"], drop_first=True, dtype=int).head(3)
```

```
   email  facebook
0      1         0
1      0         0
2      0         1
```

## 5. dummy_na — encode missing as a category

```python
pd.get_dummies(df["gold"], dummy_na=True, dtype=int).iloc[[0, 26, 31]]
```

```
    account  billing  delivery  technical  NaN
0         0        1         0          0    0
26        0        0         0          0    1
31        0        0         0          0    1
```

## 6. sparse — many categories

For high-cardinality columns most cells are 0. Sparse columns store only the non-zero entries:

```python
d = pd.get_dummies(df["ticket_id"], dtype=int)
s = pd.get_dummies(df["ticket_id"], dtype=int, sparse=True)
d.memory_usage().sum(), s.memory_usage().sum()
```

```
(np.int64(7812), np.int64(516))
```

## 7. Multi-label tags — str.get_dummies

For pipe-separated multi-labels, the `.str` version splits and encodes in one step, giving a multi-hot target matrix:

```python
df["tags"].str.get_dummies(sep="|").head(4)
```

```
   app  crash  duplicate-charge  error-code  invoice  late  login  otp  payment  pricing  refund  urgent  wrong-item
0    0      0                 0           0        0     0      0    0        0        0       1       1           0
1    0      0                 0           0        0     1      0    0        0        0       0       0           0
2    0      0                 0           0        0     0      1    0        0        0       0       0           0
3    1      1                 0           0        0     0      0    0        0        0       0       0           0
```

## Gotchas

- Categories seen at training time but missing at inference time give **different columns**. For real models, use scikit-learn's `OneHotEncoder(handle_unknown='ignore')`, fitted on training data only.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `data` | required | Series or DataFrame to encode |
| `prefix` | `None` | prefix(es) for the new column names (str, list or dict) |
| `prefix_sep` | `'_'` | separator between prefix and category (default `'_'`) |
| `dummy_na` | `False` | add a column marking NaN |
| `columns` | `None` | which columns to encode (default: all text/category columns) |
| `sparse` | `False` | return sparse columns (memory-saving for many categories) |
| `drop_first` | `False` | drop the first category (avoids collinearity in linear models) |
| `dtype` | `None` | dtype of the new columns (default `bool`) |
