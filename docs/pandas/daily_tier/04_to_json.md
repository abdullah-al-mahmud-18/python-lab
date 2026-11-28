# `DataFrame.to_json`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_json.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Writes a DataFrame as JSON or JSON Lines, to a file or as a string.

**Where you'll use it in the ladder:** Saving predictions and judge outputs as `.jsonl` (S3, S11, S17), building SFT/DPO training files (S35, S40), and payloads for API tests.

**Returns:** `None` when writing to a path; the JSON `str` when `path_or_buf=None`.

```python
DataFrame.to_json(
    path_or_buf=None,
    *,
    orient=None,
    date_format=None,
    double_precision=10,
    force_ascii=True,
    date_unit='ms',
    default_handler=None,
    lines=False,
    compression='infer',
    index=None,
    indent=None,
    storage_options=None,
    mode='w',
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

## 1. path_or_buf / orient / lines — the shape you write

For eval sets and training data you want **JSONL**: `orient='records', lines=True`. It can be streamed, appended to and diffed, and every tool reads it.

```python
s = df[["ticket_id", "gold", "pred", "confidence"]].head(3)
print(s.to_json(orient="records", lines=True))
```

```
{"ticket_id":"T001","gold":"billing","pred":"billing","confidence":0.92}
{"ticket_id":"T002","gold":"delivery","pred":"delivery","confidence":0.81}
{"ticket_id":"T003","gold":"account","pred":"account","confidence":0.77}
```

The other orientations, for comparison:

```python
for o in ["records", "columns", "index", "split", "values"]:
    print(f"{o:8}", s.head(2).to_json(orient=o))
```

```
records  [{"ticket_id":"T001","gold":"billing","pred":"billing","confidence":0.92},{"ticket_id":"T002","gold":"delivery","pred":"delivery","confidence":0.81}]
columns  {"ticket_id":{"0":"T001","1":"T002"},"gold":{"0":"billing","1":"delivery"},"pred":{"0":"billing","1":"delivery"},"confidence":{"0":0.92,"1":0.81}}
index    {"0":{"ticket_id":"T001","gold":"billing","pred":"billing","confidence":0.92},"1":{"ticket_id":"T002","gold":"delivery","pred":"delivery","confidence":0.81}}
split    {"columns":["ticket_id","gold","pred","confidence"],"index":[0,1],"data":[["T001","billing","billing",0.92],["T002","delivery","delivery",0.81]]}
values   [["T001","billing","billing",0.92],["T002","delivery","delivery",0.81]]
```

`table` adds a schema, so dtypes survive a round trip:

```python
print(s.head(1).to_json(orient="table"))
```

```
{"schema":{"fields":[{"name":"index","type":"integer"},{"name":"ticket_id","type":"string","extDtype":"str"},{"name":"gold","type":"string","extDtype":"str"},{"name":"pred","type":"string","extDtype":"str"},{"name":"confidence","type":"number"}],"primaryKey":["index"],"pandas_version":"1.4.0"},"data":[{"index":0,"ticket_id":"T001","gold":"billing","pred":"billing","confidence":0.92}]}
```

`lines=True` with any orient other than `records` is an error:

```python
s.to_json(orient="columns", lines=True)
```

```
ValueError: 'lines' keyword only valid when 'orient' is records
```

```python
s.to_json("preds.jsonl", orient="records", lines=True)
print(open("preds.jsonl").read())
```

```
{"ticket_id":"T001","gold":"billing","pred":"billing","confidence":0.92}
{"ticket_id":"T002","gold":"delivery","pred":"delivery","confidence":0.81}
{"ticket_id":"T003","gold":"account","pred":"account","confidence":0.77}
```

## 2. index — include the row index or not

`index=False` is accepted with `split`, `table`, `records` and `values`. Only `split` and `table` would otherwise write the index (`records`/`values` never include it), so that's where it matters. It's handy when the index is just 0…n−1:

```python
print(s.head(2).to_json(orient="split", index=False))
```

```
{"columns":["ticket_id","gold","pred","confidence"],"data":[["T001","billing","billing",0.92],["T002","delivery","delivery",0.81]]}
```

```python
s.head(2).to_json(orient="columns", index=False)
```

```
ValueError: 'index=False' is only valid when 'orient' is 'split', 'table', 'records', or 'values'.
```

## 3. force_ascii — keep Bangla readable

The default escapes every non-ASCII character. For Bangla data, set `force_ascii=False`, or your JSONL becomes unreadable:

```python
bn = pd.DataFrame({"ticket_id": ["T900"], "text": ["আমার পার্সেল আসেনি"]})
print(bn.to_json(orient="records"))
print(bn.to_json(orient="records", force_ascii=False))
```

```
[{"ticket_id":"T900","text":"\u0986\u09ae\u09be\u09b0 \u09aa\u09be\u09b0\u09cd\u09b8\u09c7\u09b2 \u0986\u09b8\u09c7\u09a8\u09bf"}]
[{"ticket_id":"T900","text":"আমার পার্সেল আসেনি"}]
```

## 4. date_format / date_unit — how dates are written

The default is still `'epoch'` (milliseconds since 1970), but pandas 3.1 warns that it will switch to `'iso'` strings. Pass `date_format` explicitly; `'iso'` is the readable, portable choice:

```python
d = df[["ticket_id"]].head(1).assign(created=pd.to_datetime(df["created_at"].head(1)))
print(d.to_json(orient="records"))                                   # epoch ms
print(d.to_json(orient="records", date_unit="s"))                    # epoch seconds
print(d.to_json(orient="records", date_format="iso"))                # ISO-8601
print(d.to_json(orient="records", date_format="iso", date_unit="s"))
```

```
[{"ticket_id":"T001","created":1793524320000}]
[{"ticket_id":"T001","created":1793524320}]
[{"ticket_id":"T001","created":"2026-11-01T09:12:00.000"}]
[{"ticket_id":"T001","created":"2026-11-01T09:12:00"}]
Pandas4Warning: The default formatting of datetime/timedelta values will change from numbers ("epoch") to strings ("iso") in a future version. Specify `date_format="iso"` explicitly in the `to_json()` call to opt-in to the future behaviour and silence this warning.
```

## 5. double_precision — float digits

```python
c = df[["ticket_id", "cost_usd"]].iloc[[1]].assign(cost_usd=1/3)
print(c.to_json(orient="records"))
print(c.to_json(orient="records", double_precision=3))
```

```
[{"ticket_id":"T002","cost_usd":0.3333333333}]
[{"ticket_id":"T002","cost_usd":0.333}]
```

## 6. default_handler — objects JSON can't encode

Some objects (custom classes, `Decimal` …) have no JSON form. The handler turns them into something that does:

```python
from decimal import Decimal
x = pd.DataFrame({"ticket_id": ["T001"], "price": [Decimal("12.50")]})
print(x.to_json(orient="records"))
print(x.to_json(orient="records", default_handler=str))
```

```
[{"ticket_id":"T001","price":"12.50"}]
[{"ticket_id":"T001","price":"12.50"}]
```

## 7. indent — pretty printing

Use it for config-like files a human will read. Never use it for JSONL, where each record must stay on one line:

```python
print(s.head(1).to_json(orient="records", indent=2))
```

```
[
  {
    "ticket_id":"T001",
    "gold":"billing",
    "pred":"billing",
    "confidence":0.92
  }
]
```

## 8. mode — append to a JSONL log

Appending lets an eval harness add each new result without rewriting the file:

```python
s.head(1).to_json("log.jsonl", orient="records", lines=True)
s.iloc[[1]].to_json("log.jsonl", orient="records", lines=True, mode="a")
print(open("log.jsonl").read())
```

```
{"ticket_id":"T001","gold":"billing","pred":"billing","confidence":0.92}
{"ticket_id":"T002","gold":"delivery","pred":"delivery","confidence":0.81}
```

```python
s.to_json("log.json", orient="columns", mode="a")
```

```
ValueError: mode='a' (append) is only supported when lines is True and orient is 'records'
```

## 9. compression — compressed output

```python
import os
df.to_json("all.jsonl", orient="records", lines=True)
df.to_json("all.jsonl.gz", orient="records", lines=True)
print(os.path.getsize("all.jsonl"), os.path.getsize("all.jsonl.gz"))
```

```
8153 1529
```

## 10. storage_options — remote storage

Options for `fsspec` when writing to `s3://`, `gs://` and so on. Not run here:

```python
df.to_json("s3://evals/run-42/preds.jsonl", orient="records", lines=True, storage_options={"anon": False})
```

## Gotchas

- NaN is written as `null`, which reads back as NaN or `None` depending on the column type.
- Writing SFT data? Build a column of dicts or lists per row (e.g. `messages`) and write with `orient='records', lines=True`. The nesting is preserved.
- `to_json` without a path returns one big string, so don't use it on a 1M-row frame just to print it.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `path_or_buf` | `None` | file path or buffer; `None` returns the JSON string |
| `orient` | `None` | JSON shape: `'records'`, `'columns'` (default), `'index'`, `'split'`, `'values'`, `'table'` |
| `date_format` | `None` | `'epoch'` (numbers) or `'iso'` (ISO-8601 strings); pass it explicitly — the default will change to `'iso'` |
| `double_precision` | `10` | decimal places for floats (max 15) |
| `force_ascii` | `True` | escape non-ASCII characters as `\uXXXX` |
| `date_unit` | `'ms'` | time unit for dates: `'s'`, `'ms'`, `'us'`, `'ns'` |
| `default_handler` | `None` | function called for objects JSON can't encode |
| `lines` | `False` | write JSON Lines (requires `orient='records'`) |
| `compression` | `'infer'` | `'infer'` from extension or an explicit codec |
| `index` | `None` | include the index (only for orients that allow it) |
| `indent` | `None` | pretty-print with this many spaces |
| `storage_options` | `None` | options for remote storage |
| `mode` | `'w'` | `'w'` overwrite or `'a'` append (append needs `lines=True`, `orient='records'`) |
