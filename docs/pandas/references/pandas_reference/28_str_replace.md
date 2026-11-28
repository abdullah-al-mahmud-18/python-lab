# `Series.str.replace`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.Series.str.replace.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Replaces a substring or regex match in every string of a Series.

**Where you'll use it in the ladder:** Text normalization before TF-IDF or embeddings (S1, S7), masking PII such as phone numbers and order IDs (S12, S33 baseline), and Banglish spelling normalization (S37).

**Returns:** A `Series` of strings.

```python
Series.str.replace(pat, repl=None, n=-1, case=None, flags=0, regex=False)
```

In pandas 2+, `regex=False` is the **default**: `pat` is a plain string unless you say otherwise.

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

## 1. pat / repl — literal replacement (default)

```python
df["text"].str.replace("order", "ORDER").iloc[[0, 4, 8]].tolist()
```

```
['Refund not received for ORDER 1043', 'Charged twice for one ORDER', 'ORDER cancel korte chai']
```

## 2. regex — pattern replacement

Mask numbers (order IDs, amounts) before embedding, so that similar tickets look similar:

```python
df["text"].str.replace(r"\d+", "<NUM>", regex=True).iloc[[0, 13, 28, 29]].tolist()
```

```
['Refund not received for order <NUM>', 'Checkout page shows error <NUM>', 'Error code ERR_<NUM> on login', 'Refund still pending after <NUM> days']
```

Without `regex=True`, the pattern is taken literally and nothing matches:

```python
df["text"].str.replace(r"\d+", "<NUM>").iloc[0]
```

```
Refund not received for order 1043
```

Collapse repeated punctuation and whitespace, which is common in chat text:

```python
df["text"].str.replace(r"([?!])\1+", r"\1", regex=True).iloc[[10]].tolist()
```

```
['Where is my order?']
```

## 3. pat as a dict — many replacements in one call

A dict maps each pattern to its replacement. Here it's a tiny Banglish normalization table (common spelling variants → one form):

```python
norm = {"ase": "ache", "nai": "nei", "hoise": "hoyeche"}
df.loc[[1, 11, 27], "text"].str.replace(norm).tolist()
```

```
['amar parcel ekhono ashe nei', 'bkash payment fail hoyeche', 'cash on delivery ache?']
```

Literal keys match **inside** words too: `ase` hits "purch*ase*". Add `regex=True` with word boundaries in the keys:

```python
s = pd.Series(["purchase ase?"])
s.str.replace(norm).tolist(), s.str.replace({r"\base\b": "ache"}, regex=True).tolist()
```

```
(['purchache ache?'], ['purchase ache?'])
```

With a dict, don't pass `repl`:

```python
df["text"].str.replace({"a": "b"}, "x")
```

```
ValueError: repl cannot be used when pat is a dictionary
```

## 4. repl as a function — computed replacements

With `regex=True`, `repl` can be a function that receives each `re.Match`. Example: keep the last 2 digits of a number, mask the rest (partial PII masking):

```python
df["text"].str.replace(r"\d+", lambda m: "*" * (len(m.group()) - 2) + m.group()[-2:], regex=True).iloc[[0, 28]].tolist()
```

```
['Refund not received for order **43', 'Error code ERR_**31 on login']
```

## 5. n — limit replacements per string

```python
pd.Series(["refund refund refund"]).str.replace("refund", "R", n=2).tolist()
```

```
['R R refund']
```

## 6. case / flags — case-insensitive

```python
df["text"].str.replace("app", "APP", case=False, regex=True).iloc[[3, 20]].tolist()
```

```
['APP crashes when I open the cart', 'APP e login hoy na']
```

```python
import re
df["text"].str.replace("app", "APP", flags=re.IGNORECASE, regex=True).iloc[[3]].tolist()
```

```
['APP crashes when I open the cart']
```

In pandas 3.1, `case=False` also works for literal (non-regex) replacement:

```python
df["text"].str.replace("app", "APP", case=False).iloc[[3, 19]].tolist()
```

```
['APP crashes when I open the cart', 'Discount code not APPlied']
```

Note T018: "applied" became "APPlied". Literal replacement has no word boundaries; use a regex with `\b` when that matters.

## Gotchas

- To replace whole cell values (not substrings), use `Series.replace({'old': 'new'})` or `map`.
- Order matters with a dict: replacements run in sequence, so one replacement can create text another one then matches.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `pat` | required | string, compiled regex, or a dict `{pattern: replacement}` |
| `repl` | `None` | replacement string, or a function of the match object (regex only) |
| `n` | `-1` | max replacements per string (`-1` = all) |
| `case` | `None` | `False` = ignore case (`None` = default, case-sensitive) |
| `flags` | `0` | `re` flags (regex only) |
| `regex` | `False` | `False` (default) literal · `True` regex |
