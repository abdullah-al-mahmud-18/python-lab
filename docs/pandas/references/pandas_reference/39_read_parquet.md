# `pandas.read_parquet`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.read_parquet.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Reads a Parquet file (or a folder of Parquet files) into a DataFrame. Parquet is columnar, compressed and **keeps dtypes**.

**Where you'll use it in the ladder:** S32 data engineering (cleaned Bangla corpus as Parquet, queried with DuckDB), Hugging Face datasets (stored as Parquet on the Hub), and large eval logs where CSV is too slow.

**Returns:** A `DataFrame`.

```python
pandas.read_parquet(
    path,
    engine=<no_default>,
    columns=None,
    storage_options=None,
    dtype_backend=<no_default>,
    filesystem=None,
    filters=None,
    to_pandas_kwargs=None,
    **kwargs,
)
```

The examples first write the ticket data as Parquet (see file 40, `to_parquet`), including a partitioned folder.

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

## 1. path — file or folder

```python
df.to_parquet("tickets.parquet", index=False)
p = pd.read_parquet("tickets.parquet")
p.shape, p.equals(df)
```

```
((32, 13), True)
```

A folder of Parquet files (for example written with `partition_cols`) is read as one table, and the partition column comes back:

```python
df.to_parquet("tickets_by_lang", partition_cols=["lang"], index=False)
import os
print(sorted(os.listdir("tickets_by_lang")))
pd.read_parquet("tickets_by_lang")["lang"].value_counts()
```

```
['lang=banglish', 'lang=en']
lang
en          21
banglish    11
Name: count, dtype: int64
```

## 2. columns — read only what you need

Parquet stores each column separately, so reading 3 of 13 columns skips most of the file. On a 10 GB corpus this is the difference between seconds and minutes:

```python
pd.read_parquet("tickets.parquet", columns=["ticket_id", "gold", "pred"]).head(3)
```

```
  ticket_id      gold      pred
0      T001   billing   billing
1      T002  delivery  delivery
2      T003   account   account
```

## 3. filters — skip rows at read time

Filters are pushed into the reader. With partitioned data, whole folders are skipped; with row-group statistics, whole chunks are. A list of tuples means AND; a list of lists means OR of ANDs:

```python
pd.read_parquet("tickets_by_lang", filters=[("lang", "==", "banglish")]).shape
```

```
(11, 13)
```

```python
pd.read_parquet("tickets.parquet", filters=[("model", "==", "llm"), ("confidence", "<", 0.6)])[["ticket_id", "confidence"]]
```

```
  ticket_id  confidence
0      T014        0.51
1      T027        0.57
```

```python
pd.read_parquet("tickets.parquet", filters=[[("channel", "==", "facebook")], [("latency_ms", ">", 850)]])[["ticket_id", "channel", "latency_ms"]]
```

```
  ticket_id   channel  latency_ms
0      T003  facebook       710.0
1      T006  facebook        10.0
2      T010  facebook         8.0
3      T014  facebook       900.0
4      T018  facebook         9.0
5      T022  facebook       770.0
6      T026  facebook       740.0
7      T030  facebook         9.0
```

## 4. engine — pyarrow

```python
pd.read_parquet("tickets.parquet", engine="pyarrow").shape
```

```
(32, 13)
```

```python
pd.read_parquet("tickets.parquet", engine="auto").shape
```

```
(32, 13)
Pandas4Warning: engine='auto' is deprecated and will be removed in a future version. Pass engine='pyarrow' or do not pass 'engine' to use the default.
```

## 5. dtype_backend — nullable or Arrow dtypes

```python
pd.read_parquet("tickets.parquet", dtype_backend="pyarrow").dtypes[["latency_ms", "tokens", "gold"]]
```

```
latency_ms          double[pyarrow]
tokens               int64[pyarrow]
gold          large_string[pyarrow]
dtype: object
```

```python
pd.read_parquet("tickets.parquet", dtype_backend="numpy_nullable").dtypes[["latency_ms", "tokens", "gold"]]
```

```
latency_ms    Float64
tokens          Int64
gold           string
dtype: object
```

## 6. to_pandas_kwargs — control the Arrow → pandas conversion

These options go to `pyarrow.Table.to_pandas()`. For example, `strings_to_categorical=True` loads every text column as `category`, which saves a lot of memory on label-like columns. (`types_mapper` is not allowed here, because pandas sets it itself.)

```python
pd.read_parquet("tickets.parquet", to_pandas_kwargs={"strings_to_categorical": True}).dtypes[["model", "lang", "confidence"]]
```

```
model         category
lang          category
confidence     float64
dtype: object
```

## 7. **kwargs — engine options

Extra keywords go to `pyarrow.parquet.read_table`, e.g. `use_threads=False` for deterministic single-threaded reads in tests:

```python
pd.read_parquet("tickets.parquet", use_threads=False).shape
```

```
(32, 13)
```

## 8. filesystem / storage_options — remote data

`filesystem` takes a pyarrow or fsspec filesystem object. Locally:

```python
import pyarrow.fs as pafs
pd.read_parquet("tickets.parquet", filesystem=pafs.LocalFileSystem()).shape
```

```
(32, 13)
```

For S3/GCS/HF Hub you'd pass `storage_options` (credentials) or an `s3fs`/`gcsfs` filesystem. Not run here, because it needs network access:

```python
pd.read_parquet("s3://corpus/bangla/clean/", storage_options={"anon": False}, columns=["text"])
pd.read_parquet("hf://datasets/<user>/<repo>/data/train-00000-of-00001.parquet")
```

## Gotchas

- Parquet keeps dtypes, so `created_at` stays datetime and categories stay categories. CSV round-trips lose that.
- For queries over many Parquet files, DuckDB (`duckdb.sql("select ... from 'data/*.parquet'").df()`) is often faster than loading everything into pandas (S32).

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `path` | required | file path, folder (partitioned dataset), URL, or file-like object |
| `engine` | `<no_default>` | `'pyarrow'` (use this); `'auto'`/`'fastparquet'` are **deprecated in 3.1** |
| `columns` | `None` | read only these columns (very cheap with Parquet) |
| `storage_options` | `None` | options for remote storage (S3, GCS, HTTP) |
| `dtype_backend` | `<no_default>` | `'numpy_nullable'` or `'pyarrow'` dtypes |
| `filesystem` | `None` | a pyarrow or fsspec filesystem object |
| `filters` | `None` | row filters pushed down to the reader, e.g. `[('lang', '==', 'banglish')]` |
| `to_pandas_kwargs` | `None` | options for pyarrow's `Table.to_pandas()` |
| `**kwargs` | — | passed on to the engine (`pyarrow.parquet.read_table`) |
