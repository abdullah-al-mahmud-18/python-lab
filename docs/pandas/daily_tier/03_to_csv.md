# `DataFrame.to_csv`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Writes a DataFrame to a CSV file, or returns the CSV text if you give no path.

**Where you'll use it in the ladder:** Saving golden sets, eval results and error-analysis sheets (S1, S5, S11, S17), and exporting tables someone will open in Excel.

**Returns:** `None` when writing to a path/buffer; the CSV as a `str` when `path_or_buf=None`.

```python
DataFrame.to_csv(
    path_or_buf=None,
    *,
    sep=',',
    na_rep='',
    float_format=None,
    columns=None,
    header=True,
    index=True,
    index_label=None,
    mode='w',
    encoding=None,
    compression='infer',
    quoting=None,
    quotechar='"',
    lineterminator=None,
    chunksize=None,
    date_format=None,
    doublequote=True,
    escapechar=None,
    decimal='.',
    errors='strict',
    storage_options=None,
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

## 1. path_or_buf — file or string

With no path you get the CSV text back. That's handy for quick checks and tests:

```python
s = df[["ticket_id", "gold", "pred", "confidence"]].head(3)
print(s.to_csv())
```

```
,ticket_id,gold,pred,confidence
0,T001,billing,billing,0.92
1,T002,delivery,delivery,0.81
2,T003,account,account,0.77
```

```python
s.to_csv("out.csv")
print(open("out.csv").read())
```

```
,ticket_id,gold,pred,confidence
0,T001,billing,billing,0.92
1,T002,delivery,delivery,0.81
2,T003,account,account,0.77
```

## 2. index / index_label — the row index

The most common mistake with `to_csv`: the default `index=True` writes the 0, 1, 2 … index as an unnamed first column. Read the file back and you get an `Unnamed: 0` column.

```python
pd.read_csv("out.csv").columns.tolist()
```

```
['Unnamed: 0', 'ticket_id', 'gold', 'pred', 'confidence']
```

```python
s.to_csv("out.csv", index=False)
pd.read_csv("out.csv").columns.tolist()
```

```
['ticket_id', 'gold', 'pred', 'confidence']
```

Keep a *meaningful* index and name it:

```python
acc = (df["gold"] == df["pred"]).groupby(df["model"]).mean().round(3)
print(acc.to_csv(index_label="model_name"))
```

```
model_name,0
llm,0.824
tfidf,0.667
```

## 3. sep / decimal — separator and decimal mark

```python
print(s.to_csv(sep="\t", index=False))
```

```
ticket_id	gold	pred	confidence
T001	billing	billing	0.92
T002	delivery	delivery	0.81
T003	account	account	0.77
```

European Excel expects `;` and a decimal comma:

```python
print(s.to_csv(sep=";", decimal=",", index=False))
```

```
ticket_id;gold;pred;confidence
T001;billing;billing;0,92
T002;delivery;delivery;0,81
T003;account;account;0,77
```

## 4. na_rep — how missing values look

```python
m = df.loc[[21, 26, 31], ["ticket_id", "gold", "latency_ms"]]
print(m.to_csv(index=False))
print(m.to_csv(index=False, na_rep="NA"))
```

```
ticket_id,gold,latency_ms
T020,delivery,10.0
T025,,690.0
T030,,9.0

ticket_id,gold,latency_ms
T020,delivery,10.0
T025,NA,690.0
T030,NA,9.0
```

## 5. float_format — number formatting

```python
print(df[["ticket_id", "cost_usd"]].iloc[1:4].to_csv(index=False))
```

```
ticket_id,cost_usd
T002,0.00042
T003,0.00046
T004,0.0
```

```python
print(df[["ticket_id", "cost_usd"]].iloc[1:4].to_csv(index=False, float_format="%.6f"))
```

```
ticket_id,cost_usd
T002,0.000420
T003,0.000460
T004,0.000000
```

A callable gives full control. Note that it applies to **every** float column:

```python
print(df[["ticket_id", "confidence"]].head(3).to_csv(index=False, float_format=lambda x: f"{x:.0%}"))
```

```
ticket_id,confidence
T001,92%
T002,81%
T003,77%
```

## 6. columns / header — what to write

`columns` picks and orders columns. `header` can be `False`, or a list of new names written instead of the real ones:

```python
print(df.head(2).to_csv(columns=["pred", "ticket_id"], index=False))
```

```
pred,ticket_id
billing,T001
delivery,T002
```

```python
print(df.head(2).to_csv(columns=["ticket_id", "pred"], header=["id", "predicted_label"], index=False))
```

```
id,predicted_label
T001,billing
T002,delivery
```

```python
print(df.head(2).to_csv(columns=["ticket_id", "pred"], header=False, index=False))
```

```
T001,billing
T002,delivery
```

## 7. mode — overwrite, append, or refuse

Appending is how you log results run by run. Write the header only the first time:

```python
run1 = pd.DataFrame({"run": [1], "model": ["tfidf"], "acc": [0.667]})
run2 = pd.DataFrame({"run": [2], "model": ["llm"], "acc": [0.824]})
run1.to_csv("runs.csv", index=False)                              # mode="w"
run2.to_csv("runs.csv", index=False, mode="a", header=False)
print(open("runs.csv").read())
```

```
run,model,acc
1,tfidf,0.667
2,llm,0.824
```

`mode='x'` refuses to overwrite an existing file, which protects a golden set:

```python
run1.to_csv("runs.csv", mode="x")
```

```
FileExistsError: [Errno 17] File exists: 'runs.csv'
```

## 8. encoding / errors — text encoding

`utf-8-sig` adds a BOM, which makes Excel display Bangla (or any non-ASCII text) correctly:

```python
bn = pd.DataFrame({"ticket_id": ["T900"], "text": ["আমার পার্সেল আসেনি"]})
bn.to_csv("bn.csv", index=False, encoding="utf-8-sig")
open("bn.csv", "rb").read()[:12]
```

```
b'\xef\xbb\xbfticket_id'
```

`errors` controls what happens when a character can't be encoded in the chosen encoding:

```python
bn.to_csv("bn_ascii.csv", index=False, encoding="ascii", errors="replace")
print(open("bn_ascii.csv").read())
```

```
ticket_id,text
T900,???? ??????? ?????
```

```python
bn.to_csv("bn_ascii.csv", index=False, encoding="ascii")
```

```
UnicodeEncodeError: 'ascii' codec can't encode characters in position 5-8: ordinal not in range(128)
```

## 9. compression — write compressed

```python
import os
df.to_csv("t.csv", index=False)
df.to_csv("t.csv.gz", index=False)                     # inferred from extension
df.to_csv("t.zip", index=False, compression={"method": "zip", "archive_name": "tickets.csv"})
for f in ["t.csv", "t.csv.gz", "t.zip"]:
    print(f, os.path.getsize(f), "bytes")
```

```
t.csv 3629 bytes
t.csv.gz 1346 bytes
t.zip 1418 bytes
```

## 10. quoting / quotechar / doublequote / escapechar — quotes

By default only fields that need it (commas, quotes, newlines) are quoted:

```python
q = pd.DataFrame({"ticket_id": ["T014", "T099"], "text": ["product vul ashche, change korbo", 'He said "refund now"']})
print(q.to_csv(index=False))
```

```
ticket_id,text
T014,"product vul ashche, change korbo"
T099,"He said ""refund now"""
```

```python
import csv
print(q.to_csv(index=False, quoting=csv.QUOTE_ALL, quotechar="'"))
```

```
'ticket_id','text'
'T014','product vul ashche, change korbo'
'T099','He said "refund now"'
```

`doublequote=False` needs an `escapechar`; otherwise pandas has no way to write the inner quote:

```python
print(q.to_csv(index=False, doublequote=False, escapechar="\\"))
```

```
ticket_id,text
T014,"product vul ashche, change korbo"
T099,He said \"refund now\"
```

```python
print(q.to_csv(index=False, doublequote=False))
```

```
Error: need to escape, but no escapechar set
```

## 11. lineterminator — line endings

```python
repr(df[["ticket_id"]].head(2).to_csv(index=False, lineterminator="\r\n"))
```

```
'ticket_id\r\nT001\r\nT002\r\n'
```

## 12. chunksize — write in batches

It doesn't change the file, only how many rows are formatted per batch. It can reduce peak memory on very large frames:

```python
df.to_csv("chunked.csv", index=False, chunksize=10)
pd.read_csv("chunked.csv").equals(df)
```

```
True
```

## 13. date_format — datetime formatting

```python
d = df[["ticket_id"]].head(2).assign(created=pd.to_datetime(df["created_at"].head(2)))
print(d.to_csv(index=False))
print(d.to_csv(index=False, date_format="%d/%m/%Y %H:%M"))
```

```
ticket_id,created
T001,2026-11-01 09:12:00
T002,2026-11-01 10:05:00

ticket_id,created
T001,01/11/2026 09:12
T002,01/11/2026 10:05
```

## 14. storage_options — remote storage

Options for `fsspec` when the path is remote. Not run here:

```python
df.to_csv("s3://evals/run-42/results.csv", index=False, storage_options={"key": "...", "secret": "..."})
```

## Gotchas

- Almost always pass `index=False` unless the index carries meaning (then name it with `index_label`).
- CSV loses dtypes: dates, categories and lists come back as text. If you only read the file back in Python, prefer Parquet (file 40).
- List columns are written as their string form (`"['refund', 'urgent']"`). Join them first (`'|'.join`) or use JSONL.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `path_or_buf` | `None` | file path or buffer; `None` returns the CSV string |
| `sep` | `','` | field separator |
| `na_rep` | `''` | string written for missing values |
| `float_format` | `None` | format for floats: `'%.3f'`, a format string, or a callable |
| `columns` | `None` | subset/order of columns to write |
| `header` | `True` | write column names (`True`), skip them (`False`), or a list of aliases |
| `index` | `True` | write the row index as the first column |
| `index_label` | `None` | column name for the index |
| `mode` | `'w'` | `'w'` overwrite, `'a'` append, `'x'` fail if the file exists |
| `encoding` | `None` | text encoding (`'utf-8-sig'` for Excel) |
| `compression` | `'infer'` | `'infer'` from extension, or a codec / dict |
| `quoting` | `None` | `csv.QUOTE_*` constant |
| `quotechar` | `'"'` | character used to quote fields |
| `lineterminator` | `None` | line ending (default `os.linesep`) |
| `chunksize` | `None` | rows written per batch |
| `date_format` | `None` | format for datetime values |
| `doublequote` | `True` | escape `"` inside a field as `""` |
| `escapechar` | `None` | escape character when `doublequote=False` |
| `decimal` | `'.'` | decimal separator for floats |
| `errors` | `'strict'` | how to handle encoding errors |
| `storage_options` | `None` | options for remote storage |
