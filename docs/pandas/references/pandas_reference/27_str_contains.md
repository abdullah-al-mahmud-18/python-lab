# `Series.str.contains`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.Series.str.contains.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** For each string, tells whether it contains a pattern (a regex by default, or a plain substring).

**Where you'll use it in the ladder:** Keyword slices in error analysis ("all tickets mentioning refund"), finding error codes like `ERR_4031` that dense retrieval misses (S18), and simple heuristic filters on corpora (S32).

**Returns:** A boolean `Series` (missing values follow `na`).

```python
Series.str.contains(pat, case=True, flags=0, na=<no_default>, regex=True)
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

## 1. pat — substring or regex

```python
df[df["text"].str.contains("order")]["text"].tolist()
```

```
['Refund not received for order 1043', 'Charged twice for one order', 'order cancel korte chai', 'Where is my order??']
```

Matching is **case-sensitive** by default. `"refund"` finds nothing, because both refund tickets start with a capital R. See `case` below:

```python
df["text"].str.contains("refund").sum()
```

```
0
```

A regex finds several keywords (and spellings) at once, here English and Banglish "refund", or a structure such as an error code:

```python
df[df["text"].str.contains(r"[Rr]efund|taka ferot")]["ticket_id"].tolist()
```

```
['T001', 'T022', 'T028']
```

```python
df[df["text"].str.contains(r"\b[A-Z]{3}_\d{4}\b")][["ticket_id", "text"]]
```

```
   ticket_id                          text
28      T027  Error code ERR_4031 on login
```

Word boundaries (`\b`) stop a short keyword matching inside longer words. `"app"` also hits "*app*lied" (T018); `\bapp\b` doesn't:

```python
df[df["text"].str.contains("app")]["ticket_id"].tolist(), df[df["text"].str.contains(r"\bapp\b")]["ticket_id"].tolist()
```

```
(['T018', 'T019'], ['T019'])
```

## 2. case / flags — case sensitivity

```python
df["text"].str.contains("refund").sum(), df["text"].str.contains("refund", case=False).sum()
```

```
(np.int64(0), np.int64(2))
```

`flags` takes the `re` module flags, which gives the same result through regex options:

```python
import re
df["text"].str.contains("refund", flags=re.IGNORECASE).sum()
```

```
2
```

## 3. regex — literal matching

Characters such as `?`, `.`, `(` and `+` are special in regex. `regex=False` matches them literally, which is also faster:

```python
df["text"].str.contains("??", regex=False).sum()
```

```
1
```

```python
df["text"].str.contains("??")
```

```
ArrowInvalid: Invalid regular expression: no argument for repetition operator: ??
```

For user-provided search terms, either set `regex=False` or escape them with `re.escape(term)`.

## 4. na — missing values

`tags` has 4 missing values. With the pandas 3 `str` dtype, missing values give `False` by default, so the result is a clean boolean mask:

```python
df["tags"].str.contains("urgent").iloc[[8, 9, 12]].tolist()
```

```
[False, True, False]
```

`na=` sets what missing values return. With `na=True` they count as matches, which is useful if "unknown" should be reviewed:

```python
df["tags"].str.contains("urgent", na=True).sum(), df["tags"].str.contains("urgent").sum()
```

```
(np.int64(8), np.int64(4))
```

On an `object` column (common when data comes from Python lists or JSON), missing values give `NaN`, and the mask can't be used to filter until you set `na=False`:

```python
o = df["tags"].astype(object)
print(o.str.contains("urgent").iloc[[8, 9]].tolist())
o[o.str.contains("urgent")]
```

```
[nan, True]
ValueError: Cannot mask with non-boolean array containing NA / NaN values
```

```python
len(o[o.str.contains("urgent", na=False)])
```

```
4
```

## Gotchas

- `.str` methods only work on string-like Series; numbers raise `AttributeError: Can only use .str accessor with string values`.
- Related: `str.startswith`, `str.endswith`, `str.match` (anchored at the start), `str.fullmatch`.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `pat` | required | pattern: regex (default) or literal string (with `regex=False`) |
| `case` | `True` | case-sensitive match (`True` default) |
| `flags` | `0` | `re` flags, e.g. `re.IGNORECASE` |
| `na` | `<no_default>` | value to return for missing strings |
| `regex` | `True` | `True` treat `pat` as regex · `False` plain substring |
