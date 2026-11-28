# `pandas.json_normalize`

> **Tier:** Less frequently · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.json_normalize.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Flattens nested JSON (dicts inside dicts, lists of records) into a flat table with dotted column names.

**Where you'll use it in the ladder:** Turning LLM API responses and agent traces into tables: `usage.prompt_tokens`, `choices[0].message`, tool-call lists (S3, S13, S20 cost analysis).

**Returns:** A `DataFrame`.

```python
pandas.json_normalize(
    data,
    record_path=None,
    meta=None,
    meta_prefix=None,
    record_prefix=None,
    errors='raise',
    sep='.',
    max_level=None,
)
```

The input here is built from the first three tickets, shaped like an LLM classification API's response log:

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

## 1. data — flatten nested dicts

```python
logs = [
    {"ticket_id": r.ticket_id, "model": r.model,
     "response": {"label": r.pred, "confidence": r.confidence,
                  "usage": {"tokens": int(r.tokens), "cost_usd": r.cost_usd}},
     "tags": [{"name": t, "source": "rule"} for t in r.tags.split("|")]}
    for r in df.head(3).itertuples()
]
logs[0]
```

```
{'ticket_id': 'T001', 'model': 'tfidf', 'response': {'label': 'billing', 'confidence': 0.92, 'usage': {'tokens': 0, 'cost_usd': 0.0}}, 'tags': [{'name': 'refund', 'source': 'rule'}, {'name': 'urgent', 'source': 'rule'}]}
```

```python
pd.json_normalize(logs)
```

```
  ticket_id  model                                          tags response.label  response.confidence  response.usage.tokens  response.usage.cost_usd
0      T001  tfidf  [{'name': 'refund', 'source': 'rule'}, {'...        billing                 0.92                      0                  0.00000
1      T002    llm          [{'name': 'late', 'source': 'rule'}]       delivery                 0.81                    210                  0.00042
2      T003    llm         [{'name': 'login', 'source': 'rule'}]        account                 0.77                    230                  0.00046
```

Lists (`tags`) stay as lists in a cell; nested **dicts** are flattened into dotted columns. A Series of dicts, for example a column of raw responses, works too:

```python
pd.json_normalize(pd.Series([l["response"] for l in logs]))
```

```
      label  confidence  usage.tokens  usage.cost_usd
0   billing        0.92             0         0.00000
1  delivery        0.81           210         0.00042
2   account        0.77           230         0.00046
```

## 2. record_path / meta — one row per list element

Make one row per tag, carrying over fields from the parent record:

```python
pd.json_normalize(logs, record_path="tags", meta=["ticket_id", ["response", "label"]])
```

```
     name source ticket_id response.label
0  refund   rule      T001        billing
1  urgent   rule      T001        billing
2    late   rule      T002       delivery
3   login   rule      T003        account
```

This is how you flatten agent traces: one row per tool call, keeping the run ID and step.

## 3. record_prefix / meta_prefix — avoid name clashes

```python
pd.json_normalize(logs, record_path="tags", meta=["ticket_id"], record_prefix="tag.", meta_prefix="run.")
```

```
  tag.name tag.source run.ticket_id
0   refund       rule          T001
1   urgent       rule          T001
2     late       rule          T002
3    login       rule          T003
```

## 4. errors — missing meta fields

Real logs are inconsistent. Here one record lacks `model`:

```python
broken = [dict(logs[0]), {k: v for k, v in logs[1].items() if k != "model"}]
pd.json_normalize(broken, record_path="tags", meta=["ticket_id", "model"])
```

```
KeyError: "Key 'model' not found. To replace missing values of 'model' with np.nan, pass in errors='ignore'"
```

```python
pd.json_normalize(broken, record_path="tags", meta=["ticket_id", "model"], errors="ignore")
```

```
     name source ticket_id  model
0  refund   rule      T001  tfidf
1  urgent   rule      T001  tfidf
2    late   rule      T002    NaN
```

## 5. sep — column name separator

Dots in column names are awkward in `query()` and in SQL. Use `_` instead:

```python
pd.json_normalize(logs, sep="_").columns.tolist()
```

```
['ticket_id', 'model', 'tags', 'response_label', 'response_confidence', 'response_usage_tokens', 'response_usage_cost_usd']
```

## 6. max_level — how deep to flatten

```python
pd.json_normalize(logs, max_level=0).columns.tolist()
```

```
['ticket_id', 'model', 'response', 'tags']
```

```python
pd.json_normalize(logs, max_level=1).columns.tolist()
```

```
['ticket_id', 'model', 'tags', 'response.label', 'response.confidence', 'response.usage']
```

## Gotchas

- For a column of JSON *strings*, parse first: `pd.json_normalize(df['raw'].map(json.loads))`.
- Lists inside records stay as lists; use `record_path` or `explode` (file 30) to turn them into rows.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `data` | required | dict, list of dicts, or a Series of dicts |
| `record_path` | `None` | path to a nested list to turn into rows |
| `meta` | `None` | fields from the parent level to repeat on each record row |
| `meta_prefix` | `None` | prefix for meta columns |
| `record_prefix` | `None` | prefix for record columns |
| `errors` | `'raise'` | `'raise'` or `'ignore'` when a `meta` key is missing |
| `sep` | `'.'` | separator for nested names (default `'.'`) |
| `max_level` | `None` | how many levels deep to flatten (`None` = all) |
