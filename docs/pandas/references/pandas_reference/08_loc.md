# `DataFrame.loc`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.loc.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Selects (or sets) rows and columns **by label**: index labels, column names, or boolean masks.

**Where you'll use it in the ladder:** Every filter you write: wrong predictions, low-confidence tickets, one language, one model. It's also the safe way to set values (`df.loc[mask, 'col'] = …`).

**Returns:** A scalar, `Series` or `DataFrame`, depending on what you select. Assignment returns nothing and changes `df` itself.

```python
df.loc[row_selector]
df.loc[row_selector, column_selector]
df.loc[row_selector, column_selector] = value
```

`loc` is an **indexer**, not a function call, so it has no keyword parameters. Instead it accepts several kinds of input in the square brackets. Each section below covers one input form. The first part selects rows; after the comma come the columns.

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

## 1. A single label

The default index is 0…31, so labels look like positions here. Use `ticket_id` as the index to see real labels:

```python
t = df.drop_duplicates().set_index("ticket_id")
t.loc["T006", ["text", "gold", "pred"]]
```

```
text    delivery charge eto beshi keno?
gold                            billing
pred                           delivery
Name: T006, dtype: str
```

This returns a Series. Wrap the label in a list (`[[...]]`) to keep a DataFrame:

```python
t.loc[["T006"], ["gold", "pred"]]
```

```
              gold      pred
ticket_id                   
T006       billing  delivery
```

A missing label raises `KeyError`:

```python
t.loc["T999"]
```

```
KeyError: 'T999'
```

`T015` appears twice (two models), so even a single label returns 2 rows:

```python
t.loc["T015", ["model", "confidence"]]
```

```
           model  confidence
ticket_id                   
T015       tfidf        0.87
T015         llm        0.94
```

## 2. A list of labels

```python
t.loc[["T011", "T001", "T024"], ["gold", "pred", "confidence"]]
```

```
                gold       pred  confidence
ticket_id                                  
T011         billing  technical        0.48
T001         billing    billing        0.92
T024       technical    billing        0.53
```

Rows come back in **your** order. Any missing label raises `KeyError` (use `.reindex` if you want NaN rows instead).

## 3. A label slice — inclusive

Unlike Python slicing, `loc` includes **both** ends:

```python
t.loc["T003":"T005", ["gold", "pred"]]
```

```
                gold       pred
ticket_id                      
T003         account    account
T004       technical  technical
T005         billing    billing
```

Column slices work the same way, by column order:

```python
t.loc["T003":"T004", "gold":"model"]
```

```
                gold       pred  confidence  model
ticket_id                                         
T003         account    account        0.77    llm
T004       technical  technical        0.88  tfidf
```

Slicing by label needs a sorted (or unique) index, otherwise pandas can't tell where `T003` starts and ends.

## 4. A boolean mask — the everyday filter

The mask is a Series of `True`/`False` with the same index. Combine conditions with `&` (and), `|` (or) and `~` (not), and **wrap each condition in parentheses**:

```python
wrong = df["gold"].notna() & (df["gold"] != df["pred"])
df.loc[wrong, ["ticket_id", "gold", "pred", "confidence", "model"]]
```

```
   ticket_id       gold       pred  confidence  model
5       T006    billing   delivery        0.55  tfidf
11      T011    billing  technical        0.48  tfidf
14      T014   delivery    billing        0.51    llm
17      T016    account  technical        0.58  tfidf
25      T024  technical    billing        0.53  tfidf
28      T027  technical    account        0.57    llm
```

```python
df.loc[(df["model"] == "llm") & (df["confidence"] < 0.6), ["ticket_id", "gold", "pred", "confidence", "model"]]
```

```
   ticket_id       gold     pred  confidence model
14      T014   delivery  billing        0.51   llm
28      T027  technical  account        0.57   llm
```

Without parentheses, `&` binds tighter than `==` and you get an error:

```python
df.loc[df["model"] == "llm" & df["confidence"] < 0.6]
```

```
TypeError: Cannot perform 'rand_' with a dtyped [float64] array and scalar of type [bool]
```

`~` negates a mask: everything that is **not** Banglish:

```python
df.loc[~(df["lang"] == "banglish"), "lang"].unique()
```

```
<ArrowStringArray>
['en']
Length: 1, dtype: str
```

## 5. A callable

A function that receives the current DataFrame. It's useful in method chains, where the intermediate frame has no variable name:

```python
(df.assign(correct=lambda d: d["gold"] == d["pred"])
   .loc[lambda d: ~d["correct"] & d["gold"].notna(), ["ticket_id", "gold", "pred"]])
```

```
   ticket_id       gold       pred
5       T006    billing   delivery
11      T011    billing  technical
14      T014   delivery    billing
17      T016    account  technical
25      T024  technical    billing
28      T027  technical    account
```

## 6. Rows and columns together

Row selector, comma, column selector. `:` means "all":

```python
df.loc[:2, ["ticket_id", "model"]]
```

```
  ticket_id  model
0      T001  tfidf
1      T002    llm
2      T003    llm
```

On the default integer index, `:2` is a **label** slice, so it includes label 2 (3 rows). `iloc[:2]` would give 2 rows.

```python
df.loc[df["lang"] == "banglish", "text"].head(3)
```

```
1           amar parcel ekhono ashe nai
2    password reset link kaj kortese na
5       delivery charge eto beshi keno?
Name: text, dtype: str
```

## 7. Setting values

`loc` on the left of `=` changes the frame. Typical use: flag rows for human review.

```python
d = df.copy()
d["needs_review"] = False
d.loc[d["confidence"] < 0.6, "needs_review"] = True
d.loc[d["needs_review"], ["ticket_id", "confidence", "needs_review"]]
```

```
   ticket_id  confidence  needs_review
5       T006        0.55          True
11      T011        0.48          True
14      T014        0.51          True
17      T016        0.58          True
25      T024        0.53          True
28      T027        0.57          True
```

Assigning to a column that doesn't exist creates it; rows not selected get NaN:

```python
d.loc[d["model"] == "llm", "provider"] = "groq"
d["provider"].value_counts(dropna=False)
```

```
provider
groq    17
NaN     15
Name: count, dtype: int64
```

**Chained assignment never works in pandas 3** (Copy-on-Write). `d[mask]['col'] = …` changes a temporary copy, not `d`, and pandas warns you:

```python
d[d["confidence"] < 0.6]["needs_review"] = "maybe"
d["needs_review"].unique()
```

```
[False  True]
ChainedAssignmentError: A value is being set on a copy of a DataFrame or Series through chained assignment.
```

## Gotchas

- `loc` slices include the end label; `iloc` slices exclude the end position.
- Use `.notna()` in masks when comparing columns that may contain NaN.
- Always do assignment in one step, `df.loc[mask, 'col'] = value`, never `df[mask]['col'] = value`.

## Quick reference

| Input | Meaning |
|---|---|
| `label` | one index label → that row (as a Series) |
| `list of labels` | several rows/columns, in the order you give |
| `slice 'a':'b'` | label range, **both ends included** |
| `boolean mask` | a `True`/`False` Series aligned on the index |
| `callable` | a function of the DataFrame that returns any of the above |
| `row, col tuple` | select rows and columns at once |
| `assignment` | `df.loc[rows, cols] = value` sets values |
