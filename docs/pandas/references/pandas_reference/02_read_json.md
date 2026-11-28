# `pandas.read_json`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.read_json.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Reads JSON or **JSON Lines** (one JSON object per line, `.jsonl`) into a DataFrame or Series.

**Where you'll use it in the ladder:** JSONL is the default format for LLM eval sets, model outputs, judge results, fine-tuning data (S35 SFT, S40 DPO pairs) and logged traces. Expect to read `.jsonl` more often than plain JSON.

**Returns:** `DataFrame` (or `Series` with `typ='series'`); a `JsonReader` when `chunksize` is set.

```python
pandas.read_json(
    path_or_buf,
    *,
    orient=None,
    typ='frame',
    dtype=None,
    convert_axes=None,
    convert_dates=<no_default>,
    keep_default_dates=<no_default>,
    precise_float=False,
    date_unit=None,
    encoding=None,
    encoding_errors='strict',
    lines=False,
    chunksize=None,
    compression='infer',
    nrows=None,
    storage_options=None,
    dtype_backend=<no_default>,
    engine='ujson',
)
```

The examples write a few small JSON/JSONL files from the ticket table first, so every orientation can be shown on the same data.

```text
orient  | JSON shape
--------|-------------------------------------------------------------
records | [{"ticket_id":"T001","pred":"billing"}, ...]
columns | {"ticket_id":{"0":"T001",...}, "pred":{...}}   (DataFrame default)
index   | {"0":{"ticket_id":"T001","pred":"billing"}, ...}
split   | {"columns":[...], "index":[...], "data":[[...], ...]}
values  | [["T001","billing"], ...]
table   | {"schema":{...}, "data":[...]}   (keeps dtypes)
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

## 1. path_or_buf / lines — JSON vs JSON Lines

First, write the ticket table as JSONL, the way an eval harness saves predictions:

```python
small = df[["ticket_id", "lang", "gold", "pred", "confidence"]].head(4)
small.to_json("preds.jsonl", orient="records", lines=True)
print(open("preds.jsonl").read())
```

```
{"ticket_id":"T001","lang":"en","gold":"billing","pred":"billing","confidence":0.92}
{"ticket_id":"T002","lang":"banglish","gold":"delivery","pred":"delivery","confidence":0.81}
{"ticket_id":"T003","lang":"banglish","gold":"account","pred":"account","confidence":0.77}
{"ticket_id":"T004","lang":"en","gold":"technical","pred":"technical","confidence":0.88}
```

```python
pd.read_json("preds.jsonl", lines=True)
```

```
  ticket_id      lang       gold       pred  confidence
0      T001        en    billing    billing        0.92
1      T002  banglish   delivery   delivery        0.81
2      T003  banglish    account    account        0.77
3      T004        en  technical  technical        0.88
```

Without `lines=True`, a JSONL file is **not** valid JSON:

```python
pd.read_json("preds.jsonl")
```

```
ValueError: Trailing data at position 84
```

Literal JSON strings must be wrapped in `StringIO`. Passing a raw string is treated as a path:

```python
from io import StringIO
pd.read_json(StringIO('[{"ticket_id":"T001","pred":"billing"},{"ticket_id":"T002","pred":"delivery"}]'))
```

```
  ticket_id      pred
0      T001   billing
1      T002  delivery
```

## 2. orient — the JSON shape

Write the same 3 rows in each orientation, then read each one back with the matching `orient`:

```python
s = df[["ticket_id", "pred"]].head(3)
for o in ["records", "columns", "index", "split", "values"]:
    print(f"{o:8}", s.to_json(orient=o))
```

```
records  [{"ticket_id":"T001","pred":"billing"},{"ticket_id":"T002","pred":"delivery"},{"ticket_id":"T003","pred":"account"}]
columns  {"ticket_id":{"0":"T001","1":"T002","2":"T003"},"pred":{"0":"billing","1":"delivery","2":"account"}}
index    {"0":{"ticket_id":"T001","pred":"billing"},"1":{"ticket_id":"T002","pred":"delivery"},"2":{"ticket_id":"T003","pred":"account"}}
split    {"columns":["ticket_id","pred"],"index":[0,1,2],"data":[["T001","billing"],["T002","delivery"],["T003","account"]]}
values   [["T001","billing"],["T002","delivery"],["T003","account"]]
```

```python
pd.read_json(StringIO(s.to_json(orient="split")), orient="split")
```

```
  ticket_id      pred
0      T001   billing
1      T002  delivery
2      T003   account
```

```python
pd.read_json(StringIO(s.to_json(orient="index")), orient="index")
```

```
  ticket_id      pred
0      T001   billing
1      T002  delivery
2      T003   account
```

`values` has no column names, so you get 0, 1, …:

```python
pd.read_json(StringIO(s.to_json(orient="values")), orient="values")
```

```
      0         1
0  T001   billing
1  T002  delivery
2  T003   account
```

A mismatched `orient` gives a wrong shape or an error, so always match the writer:

```python
pd.read_json(StringIO(s.to_json(orient="records")), orient="split")
```

```
AttributeError: 'list' object has no attribute 'items'
```

## 3. typ — DataFrame or Series

```python
counts = df["pred"].value_counts()
txt = counts.to_json()
print(txt)
pd.read_json(StringIO(txt), typ="series")
```

```
{"billing":11,"account":8,"delivery":7,"technical":6}
billing      11
account       8
delivery      7
technical     6
dtype: int64
```

## 4. dtype — type inference

By default pandas infers types. That can bite with IDs that look numeric:

```python
raw = '[{"order_id":"00123","amount":"500"},{"order_id":"00456","amount":"250"}]'
print(pd.read_json(StringIO(raw)).dtypes)
print(pd.read_json(StringIO(raw)))
```

```
order_id    int64
amount      int64
dtype: object
   order_id  amount
0       123     500
1       456     250
```

```python
print(pd.read_json(StringIO(raw), dtype=False))
print(pd.read_json(StringIO(raw), dtype={"order_id": "str", "amount": "int64"}).dtypes)
```

```
  order_id amount
0    00123    500
1    00456    250
order_id      str
amount      int64
dtype: object
```

## 5. convert_axes — index and column label types

With `orient='index'` the row labels come from JSON object keys, which are always strings. `convert_axes=True` (the default here) turns `"0"`, `"1"` back into integers:

```python
j = s.to_json(orient="index")
print(pd.read_json(StringIO(j), orient="index").index)
print(pd.read_json(StringIO(j), orient="index", convert_axes=False).index)
```

```
Index([0, 1, 2], dtype='int64')
Index(['0', '1', '2'], dtype='str')
```

## 6. convert_dates / keep_default_dates / date_unit — dates

JSON has no date type. pandas parses a column as dates when `convert_dates` lists it, or when `keep_default_dates=True` and the name looks like a date: it ends in `_at` or `_time`, starts with `timestamp`, or is `modified`/`date`/`datetime`. `created_at` qualifies.

**Both `convert_dates` and `keep_default_dates` are deprecated in pandas 3.1.** The recommended replacement is `dtype=False` (no guessing), then `pd.to_datetime()` on the columns you want (file 42). They still work, and the warnings below show it:

```python
df[["ticket_id", "created_at"]].head(2).to_json("dates.jsonl", orient="records", lines=True)
print(pd.read_json("dates.jsonl", lines=True).dtypes)
print(pd.read_json("dates.jsonl", lines=True, keep_default_dates=False).dtypes)
```

```
ticket_id                str
created_at    datetime64[us]
dtype: object
ticket_id     str
created_at    str
dtype: object
Pandas4Warning: The 'keep_default_dates' keyword in read_json is deprecated and will be removed in a future version. Pass dtype=False to disable type conversion, or parse date columns with pd.to_datetime after reading.
```

`convert_dates=False` turns the feature off; a list parses exactly those columns:

```python
raw = '[{"id":"T001","when":"2026-11-01 09:12"}]'
print(pd.read_json(StringIO(raw)).dtypes["when"])
print(pd.read_json(StringIO(raw), convert_dates=["when"]).dtypes["when"])
```

```
str
datetime64[us]
Pandas4Warning: The 'convert_dates' keyword in read_json is deprecated and will be removed in a future version. Pass dtype=False to disable type conversion, or parse date columns with pd.to_datetime after reading.
```

Numeric epoch timestamps need the right `date_unit`. Here they're in **seconds**. The future-proof way is `pd.to_datetime(col, unit='s')`:

```python
raw = '[{"id":"T001","created_at":1793524320}]'
print(pd.read_json(StringIO(raw), date_unit="s"))
```

```
     id          created_at
0  T001 2026-11-01 09:12:00
```

## 7. precise_float — exact float decoding

The default decoder is fast but can differ from Python's `float()` in the last digit for some values. `precise_float=True` uses exact decoding. It matters when you compare logprobs or scores bit-for-bit:

```python
raw = '[{"logprob": -0.1234567890123456789}]'
print(repr(pd.read_json(StringIO(raw))["logprob"][0]))
print(repr(pd.read_json(StringIO(raw), precise_float=True)["logprob"][0]))
```

```
np.float64(-0.12345678901234501)
np.float64(-0.12345678901234568)
```

## 8. encoding / encoding_errors — bytes → text

```python
with open("latin.jsonl", "wb") as f:
    f.write('{"ticket_id":"T900","text":"café closed"}\n'.encode("latin-1"))
print(pd.read_json("latin.jsonl", lines=True, encoding="latin-1"))
print(pd.read_json("latin.jsonl", lines=True, encoding_errors="replace"))
```

```
  ticket_id         text
0      T900  café closed
  ticket_id         text
0      T900  caf� closed
```

## 9. chunksize / nrows — big JSONL files

Both need `lines=True`. `nrows` peeks at the start; `chunksize` streams the whole file in pieces:

```python
df.to_json("all.jsonl", orient="records", lines=True)
pd.read_json("all.jsonl", lines=True, nrows=2)[["ticket_id", "pred"]]
```

```
  ticket_id      pred
0      T001   billing
1      T002  delivery
```

```python
correct = total = 0
with pd.read_json("all.jsonl", lines=True, chunksize=10) as reader:
    for chunk in reader:
        correct += (chunk["gold"] == chunk["pred"]).sum()
        total += len(chunk)
print(f"{correct}/{total} correct")
```

```
24/32 correct
```

## 10. compression — compressed JSONL

```python
df.to_json("all.jsonl.gz", orient="records", lines=True)       # gzip inferred from .gz
pd.read_json("all.jsonl.gz", lines=True).shape
```

```
(32, 13)
```

```python
pd.read_json("all.jsonl.gz", lines=True, compression="gzip").shape
```

```
(32, 13)
```

## 11. storage_options — remote files

Same idea as in `read_csv`: options for `fsspec` (credentials, headers). Not run here, because it needs network access:

```python
pd.read_json("s3://evals/run-42/preds.jsonl", lines=True, storage_options={"anon": False})
```

## 12. dtype_backend — nullable or Arrow dtypes

```python
pd.read_json("all.jsonl", lines=True, dtype_backend="numpy_nullable").dtypes[["latency_ms", "tokens", "gold"]]
```

```
latency_ms     Int64
tokens         Int64
gold          string
dtype: object
```

```python
pd.read_json("all.jsonl", lines=True, dtype_backend="pyarrow").dtypes[["latency_ms", "tokens", "gold"]]
```

```
latency_ms     int64[pyarrow]
tokens         int64[pyarrow]
gold          string[pyarrow]
dtype: object
```

## 13. engine — ujson or pyarrow

`engine='pyarrow'` only works with `lines=True` and a path. It's much faster on large JSONL, but it doesn't support most of the other options:

```python
pd.read_json("all.jsonl", lines=True, engine="pyarrow").shape
```

```
(32, 13)
```

```python
pd.read_json("all.jsonl", engine="pyarrow")
```

```
ValueError: currently pyarrow engine only supports the line-delimited JSON format
```

## Gotchas

- For nested JSON (API responses, `usage: {prompt_tokens: …}`), `read_json` leaves dicts inside cells. Use `pd.json_normalize` (file 41) to flatten them.
- Large integer IDs (> 2^53) can lose precision when JSON numbers go through floats. Store IDs as strings.
- Hugging Face datasets: `datasets.load_dataset(...).to_pandas()` is often easier than reading the raw files.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `path_or_buf` | required | path, URL or file-like object (a literal JSON string must be wrapped in `StringIO`) |
| `orient` | `None` | shape of the JSON (`'records'`, `'columns'`, `'index'`, `'split'`, `'values'`, `'table'`) |
| `typ` | `'frame'` | `'frame'` or `'series'` |
| `dtype` | `None` | `True` = infer types, `False` = don't, or a `{col: dtype}` dict |
| `convert_axes` | `None` | try to convert index/column labels to proper types |
| `convert_dates` | `<no_default>` | **deprecated in 3.1** — parse date-like columns; use `pd.to_datetime` after reading |
| `keep_default_dates` | `<no_default>` | **deprecated in 3.1** — auto-parse date-named columns (`*_at`, `*_time`, …) |
| `precise_float` | `False` | use the slower, exact float decoder |
| `date_unit` | `None` | unit of numeric timestamps (`'s'`, `'ms'`, `'us'`, `'ns'`) |
| `encoding` | `None` | text encoding (default UTF-8) |
| `encoding_errors` | `'strict'` | how to handle undecodable bytes |
| `lines` | `False` | `True` = JSON Lines (one object per line) |
| `chunksize` | `None` | with `lines=True`, return a reader yielding DataFrames of this many rows |
| `compression` | `'infer'` | `'infer'` from extension or an explicit codec |
| `nrows` | `None` | with `lines=True`, read only the first n lines |
| `storage_options` | `None` | options for remote storage (S3, HTTP headers…) |
| `dtype_backend` | `<no_default>` | `'numpy_nullable'` or `'pyarrow'` dtypes |
| `engine` | `'ujson'` | `'ujson'` (default) or `'pyarrow'` (JSON Lines only) |
