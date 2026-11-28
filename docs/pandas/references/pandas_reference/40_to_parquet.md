# `DataFrame.to_parquet`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_parquet.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Writes a DataFrame to Parquet: columnar, compressed, typed.

**Where you'll use it in the ladder:** S32: storing the cleaned corpus and golden sets as Parquet for DuckDB/Spark and HF Hub releases; also any intermediate result you'll read back in Python.

**Returns:** `None` when writing to a path; the file as `bytes` when `path=None`.

```python
DataFrame.to_parquet(
    path=None,
    *,
    engine=<no_default>,
    compression='snappy',
    index=None,
    partition_cols=None,
    storage_options=None,
    filesystem=None,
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

## 1. path — file, folder or bytes

```python
import os
df.to_parquet("t.parquet")
df.to_csv("t.csv", index=False)
os.path.getsize("t.parquet"), os.path.getsize("t.csv")
```

```
(10055, 3629)
```

On 32 rows Parquet is *bigger* (it stores a schema and metadata). From a few thousand rows up it's usually several times smaller than CSV, and much faster to read.

```python
b = df.to_parquet()
type(b), len(b)
```

```
(<class 'bytes'>, 10055)
```

Types survive the round trip; with CSV they don't:

```python
typed = df.assign(created_at=pd.to_datetime(df["created_at"]), model=df["model"].astype("category"))
typed.to_parquet("typed.parquet"); typed.to_csv("typed.csv", index=False)
pd.DataFrame({"parquet": pd.read_parquet("typed.parquet").dtypes, "csv": pd.read_csv("typed.csv").dtypes}).loc[["created_at", "model", "latency_ms"]]
```

```
                   parquet      csv
created_at  datetime64[us]      str
model             category      str
latency_ms         float64  float64
```

## 2. compression — size vs speed

```python
big = pd.concat([df] * 500, ignore_index=True)
for c in ["snappy", "gzip", "zstd", None]:
    big.to_parquet(f"big_{c}.parquet", compression=c)
    print(f"{str(c):7}", os.path.getsize(f"big_{c}.parquet"), "bytes")
big.to_csv("big.csv", index=False)
print("csv    ", os.path.getsize("big.csv"), "bytes")
```

```
snappy  15439 bytes
gzip    11301 bytes
zstd    10773 bytes
None    109345 bytes
csv     1765598 bytes
```

## 3. index — keep the index or not

```python
f = df.set_index("ticket_id")
f.to_parquet("idx_true.parquet")                  # index=None → a non-default index is kept
pd.read_parquet("idx_true.parquet").index[:3].tolist()
```

```
['T001', 'T002', 'T003']
```

```python
f.to_parquet("idx_false.parquet", index=False)
pd.read_parquet("idx_false.parquet").index[:3].tolist(), "ticket_id" in pd.read_parquet("idx_false.parquet").columns
```

```
([0, 1, 2], False)
```

With `index=False` the `ticket_id` index is **lost**. Reset it into a column first if you want to keep it.

## 4. partition_cols — one folder per value

```python
df.to_parquet("parts", partition_cols=["model", "lang"])
for root, dirs, files in sorted(os.walk("parts")):
    if files:
        print(root, len(files), "file(s)")
```

```
parts/model=llm/lang=banglish 1 file(s)
parts/model=llm/lang=en 1 file(s)
parts/model=tfidf/lang=banglish 1 file(s)
parts/model=tfidf/lang=en 1 file(s)
```

Readers can skip whole folders with `filters` (file 39). Partition by columns you filter on often and that have few distinct values; never by IDs.

## 5. engine — pyarrow

```python
df.to_parquet("e.parquet", engine="pyarrow")
```

```python
df.to_parquet("e.parquet", engine="fastparquet")
```

```
ImportError: `Import fastparquet` failed. fastparquet is required for parquet support. Use pip, conda, or your preferred package management tool to install the fastparquet package.
Pandas4Warning: The 'fastparquet' engine is deprecated and will be removed in a future version. Use 'pyarrow' instead.
```

## 6. **kwargs — engine options

`row_group_size` controls how many rows go in each chunk. Smaller groups let filters skip more data, but add overhead:

```python
import pyarrow.parquet as pq
big.to_parquet("rg.parquet", row_group_size=4000)
pq.ParquetFile("rg.parquet").num_row_groups
```

```
4
```

## 7. filesystem / storage_options — remote targets

```python
import pyarrow.fs as pafs
df.to_parquet("fs.parquet", filesystem=pafs.LocalFileSystem())
os.path.exists("fs.parquet")
```

```
True
```

```python
df.to_parquet("s3://corpus/bangla/clean/part-000.parquet", storage_options={"key": "...", "secret": "..."})
```

## Gotchas

- Parquet needs `pyarrow` (`pip install pyarrow`).
- Columns with mixed Python types (e.g. ints and strings in one `object` column) fail to write. Fix the dtype first.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `path` | `None` | file path, folder (with `partition_cols`), or `None` to return bytes |
| `engine` | `<no_default>` | `'pyarrow'` (use this); `'auto'`/`'fastparquet'` are **deprecated in 3.1** |
| `compression` | `'snappy'` | `'snappy'` (default), `'gzip'`, `'brotli'`, `'lz4'`, `'zstd'`, or `None` |
| `index` | `None` | `True` write the index, `False` don't, `None` (default) only if it's not a plain RangeIndex |
| `partition_cols` | `None` | write a folder tree split by these columns |
| `storage_options` | `None` | options for remote storage |
| `filesystem` | `None` | a pyarrow or fsspec filesystem object |
| `**kwargs` | — | passed to the engine (e.g. `row_group_size`) |
