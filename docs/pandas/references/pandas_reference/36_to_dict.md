# `DataFrame.to_dict`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_dict.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Converts a DataFrame to Python dicts/lists in one of several shapes.

**Where you'll use it in the ladder:** Turning rows into request payloads or prompt variables (`orient='records'`, S3/S13), building label↔ID maps for training (S22/S23), and sending results to JSON APIs.

**Returns:** A `dict`, or a `list` of dicts for `orient='records'`.

```python
DataFrame.to_dict(orient='dict', *, into=dict, index=True)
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

## 1. orient — the shape

```python
s = df[["ticket_id", "pred", "confidence"]].head(2)
```

`'records'`, one dict per row, is the one you'll use most: rows as JSON-ready objects:

```python
s.to_dict(orient="records")
```

```
[{'ticket_id': 'T001', 'pred': 'billing', 'confidence': 0.92}, {'ticket_id': 'T002', 'pred': 'delivery', 'confidence': 0.81}]
```

Feeding rows into a prompt template:

```python
tmpl = "Ticket {ticket_id}: model said {pred} ({confidence:.0%})"
[tmpl.format(**r) for r in s.to_dict("records")]
```

```
['Ticket T001: model said billing (92%)', 'Ticket T002: model said delivery (81%)']
```

All the other shapes, for comparison:

```python
for o in ["dict", "list", "split", "index"]:
    print(f"{o:6}", s.to_dict(orient=o))
```

```
dict   {'ticket_id': {0: 'T001', 1: 'T002'}, 'pred': {0: 'billing', 1: 'delivery'}, 'confidence': {0: 0.92, 1: 0.81}}
list   {'ticket_id': ['T001', 'T002'], 'pred': ['billing', 'delivery'], 'confidence': [0.92, 0.81]}
split  {'index': [0, 1], 'columns': ['ticket_id', 'pred', 'confidence'], 'data': [['T001', 'billing', 0.92], ['T002', 'delivery', 0.81]]}
index  {0: {'ticket_id': 'T001', 'pred': 'billing', 'confidence': 0.92}, 1: {'ticket_id': 'T002', 'pred': 'delivery', 'confidence': 0.81}}
```

```python
s.to_dict(orient="tight")
```

```
{'index': [0, 1], 'columns': ['ticket_id', 'pred', 'confidence'], 'data': [['T001', 'billing', 0.92], ['T002', 'delivery', 0.81]], 'index_names': [None], 'column_names': [None]}
```

```python
type(s.to_dict(orient="series")["pred"])
```

```
<class 'pandas.Series'>
```

`'index'` keyed by a meaningful index makes a lookup table:

```python
df.drop_duplicates("ticket_id").set_index("ticket_id")[["gold"]].head(3).to_dict(orient="index")
```

```
{'T001': {'gold': 'billing'}, 'T002': {'gold': 'delivery'}, 'T003': {'gold': 'account'}}
```

For a simple key → value map, use a Series:

```python
label2id = {l: i for i, l in enumerate(sorted(df["gold"].dropna().unique()))}
label2id
```

```
{'account': 0, 'billing': 1, 'delivery': 2, 'technical': 3}
```

## 2. into — which mapping type

`defaultdict` must be passed as an **instance**:

```python
from collections import OrderedDict, defaultdict
print(type(s.to_dict(into=OrderedDict)))
print(s.to_dict("records", into=defaultdict(list))[0])
```

```
<class 'collections.OrderedDict'>
defaultdict(<class 'list'>, {'ticket_id': 'T001', 'pred': 'billing', 'confidence': 0.92})
```

```python
s.to_dict(into=defaultdict)
```

```
TypeError: to_dict() only accepts initialized defaultdicts
```

## 3. index — drop the index from split/tight

```python
s.to_dict(orient="split", index=False)
```

```
{'columns': ['ticket_id', 'pred', 'confidence'], 'data': [['T001', 'billing', 0.92], ['T002', 'delivery', 0.81]]}
```

```python
s.to_dict(orient="records", index=False)
```

```
ValueError: 'index=False' is only valid when 'orient' is 'split' or 'tight'
```

## Gotchas

- Values come back as NumPy scalars in some versions or dtypes. `json.dumps` can fail on `np.int64`; use `df.to_json` for JSON output, or convert with `.item()`.
- NaN stays `nan` (a float), not `None`.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `orient` | `'dict'` | `'dict'` (default), `'list'`, `'series'`, `'split'`, `'tight'`, `'records'`, `'index'` |
| `into` | `dict` | mapping class (or instance, for `defaultdict`) to build |
| `index` | `True` | include the index (only for `'split'` / `'tight'`) |
