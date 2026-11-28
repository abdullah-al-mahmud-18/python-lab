# `DataFrame.astype`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.astype.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Converts columns to another dtype: int, float, string, category, bool, nullable types and so on.

**Where you'll use it in the ladder:** Shrinking memory on large datasets (`category`, `int32`, S32), fixing IDs read as numbers, and preparing label columns for training (S22).

**Returns:** A new object with converted dtypes.

```python
DataFrame.astype(dtype, copy=<no_default>, errors='raise')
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

## 1. dtype — one type for all columns

```python
df[["tokens", "confidence"]].astype("float32").dtypes
```

```
tokens        float32
confidence    float32
dtype: object
```

## 2. dtype — per column

```python
t = df.astype({"model": "category", "lang": "category", "tokens": "int32"})
t.dtypes[["model", "lang", "tokens"]]
```

```
model     category
lang      category
tokens       int32
dtype: object
```

`category` stores each distinct string once. On millions of rows with few distinct values (labels, languages, models) memory drops a lot:

```python
df[["model", "lang"]].memory_usage(deep=True).sum(), t[["model", "lang"]].memory_usage(deep=True).sum()
```

```
(np.int64(900), np.int64(248))
```

An ordered category gives labels a real order (useful for severity levels or confidence buckets):

```python
order = pd.CategoricalDtype(["low", "medium", "high"], ordered=True)
s = pd.Series(["high", "low", "medium"]).astype(order)
s.sort_values().tolist(), (s > "low").tolist()
```

```
(['low', 'medium', 'high'], [True, False, True])
```

## 3. Nullable types — ints with missing values

`int64` can't hold NaN; the nullable `Int64` (capital I) can:

```python
df["latency_ms"].astype("int64")
```

```
IntCastingNaNError: Cannot convert non-finite values (NA or inf) to integer. Replace or remove non-finite values or cast to an integer type that supports these values (e.g. 'Int64')
```

```python
df["latency_ms"].astype("Int64").iloc[20:23]
```

```
20     730
21      10
22    <NA>
Name: latency_ms, dtype: Int64
```

Floats with decimals can't be converted to integers safely:

```python
df["confidence"].astype("Int64")
```

```
TypeError: cannot safely cast non-equivalent object to int64
```

## 4. Strings and booleans

```python
df["tokens"].astype("str").head(3).tolist()
```

```
['0', '210', '230']
```

Careful: `astype(bool)` on text makes every non-empty string `True`, including `'False'`:

```python
pd.Series(["True", "False", ""]).astype(bool).tolist()
```

```
[True, True, False]
```

```python
pd.Series(["True", "False"]).map({"True": True, "False": False}).tolist()
```

```
[True, False]
```

## 5. errors — raise or ignore

```python
pd.Series(["12", "8", "timeout"]).astype("int64")
```

```
ValueError: invalid literal for int() with base 10: 'timeout'
```

```python
pd.Series(["12", "8", "timeout"]).astype("int64", errors="ignore").tolist()
```

```
['12', '8', 'timeout']
```

`errors='ignore'` returns the input **unchanged**, so nothing is converted. To convert what you can and turn the rest into NaN, use `pd.to_numeric(..., errors='coerce')`:

```python
pd.to_numeric(pd.Series(["12", "8", "timeout"]), errors="coerce").tolist()
```

```
[12.0, 8.0, nan]
```

## 6. copy — deprecated

```python
df["tokens"].astype("int32", copy=False).dtype
```

```
int32
Pandas4Warning: The copy keyword is deprecated and will be removed in a future version. Copy-on-Write is active in pandas since 3.0 which utilizes a lazy copy mechanism that defers copies until necessary. Use .copy() to make an eager copy if necessary.
```

## Gotchas

- Changing a column of IDs from int to str after loading can't bring back lost leading zeros. Use `dtype=` at read time (file 01).
- Check `df.dtypes` after `astype`. It returns a new object; it doesn't change `df` unless you reassign.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `dtype` | required | one dtype for all columns, or `{column: dtype}` |
| `copy` | `<no_default>` | **deprecated** — no effect under Copy-on-Write |
| `errors` | `'raise'` | `'raise'` (default) or `'ignore'` (return the original on failure) |
