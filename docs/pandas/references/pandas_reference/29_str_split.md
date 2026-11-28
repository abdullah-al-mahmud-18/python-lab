# `Series.str.split`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.Series.str.split.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Splits each string on a separator, into a list per row or into separate columns.

**Where you'll use it in the ladder:** Turning `refund|urgent` tags into lists before `explode` (tag statistics, S17 taxonomies), whitespace tokenization baselines (S1, S32 tokens-per-word), and parsing composite IDs.

**Returns:** A `Series` of lists, or a `DataFrame` with `expand=True`.

```python
Series.str.split(pat=None, *, n=-1, expand=False, regex=None)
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

## 1. pat — the separator

```python
df["tags"].str.split("|").head(5)
```

```
0              [refund, urgent]
1                        [late]
2                       [login]
3                  [crash, app]
4    [refund, duplicate-charge]
Name: tags, dtype: object
```

Missing values stay missing. They are not turned into an empty list.

`pat=None` (default) splits on any run of whitespace. That's the simplest word tokenizer, enough for a words-per-ticket count:

```python
df["text"].str.split().str.len().groupby(df["lang"]).mean().round(2)
```

```
lang
banglish    4.64
en          4.76
Name: text, dtype: float64
```

## 2. expand — columns instead of lists

```python
df["tags"].str.split("|", expand=True).head(5)
```

```
        0                 1
0  refund            urgent
1    late               NaN
2   login               NaN
3   crash               app
4  refund  duplicate-charge
```

Parse `created_at` into date and time columns:

```python
df["created_at"].str.split(" ", expand=True).set_axis(["date", "time"], axis=1).head(3)
```

```
         date   time
0  2026-11-01  09:12
1  2026-11-01  10:05
2  2026-11-01  14:40
```

## 3. n — limit the number of splits

Split only at the first separator. It's useful when the remainder may itself contain the separator:

```python
pd.Series(["billing|refund|urgent|vip"]).str.split("|", n=1, expand=True)
```

```
         0                  1
0  billing  refund|urgent|vip
```

## 4. regex — separator as a pattern

Split on several separators at once (pipe, comma or semicolon, with optional spaces):

```python
pd.Series(["refund, urgent;vip|late"]).str.split(r"\s*[|,;]\s*", regex=True).tolist()
```

```
[['refund', 'urgent', 'vip', 'late']]
```

**Careful:** a multi-character `pat` is treated as a regex by default (`regex=None`). A single `|` is literal, but `'||'` would be the regex "empty or empty":

```python
s = pd.Series(["a||b"])
print(s.str.split("||").tolist())
print(s.str.split("||", regex=False).tolist())
```

```
[['', 'a', '|', '|', 'b', '']]
[['a', 'b']]
```

## 5. Getting pieces out of the lists

`.str[i]` picks an element from each list. `.str.len()` counts the pieces:

```python
df.assign(first_tag=df["tags"].str.split("|").str[0], n_tags=df["tags"].str.split("|").str.len())[["ticket_id", "first_tag", "n_tags"]].head(5)
```

```
  ticket_id first_tag  n_tags
0      T001    refund     2.0
1      T002      late     1.0
2      T003     login     1.0
3      T004     crash     2.0
4      T005    refund     2.0
```

## Gotchas

- Whitespace splitting is **not** what an LLM tokenizer does. For token counts, use the model's tokenizer (S3, S32).
- Lists in cells are fine for `explode` (file 30), but they break `drop_duplicates` and `groupby` keys (unhashable). Explode or join them back first.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `pat` | `None` | separator string or regex (`None` = any whitespace) |
| `n` | `-1` | max number of splits (`-1` = all) |
| `expand` | `False` | `True` = one column per piece (a DataFrame) |
| `regex` | `None` | `None` = auto (regex if `len(pat) > 1`), `True`, or `False` |
