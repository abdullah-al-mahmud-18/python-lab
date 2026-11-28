# `DataFrame.query`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.query.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Filters rows with a boolean expression written as a **string**, e.g. `"model == 'llm' and confidence < 0.6"`.

**Where you'll use it in the ladder:** Readable filters in error analysis (S5, S11, S17) and benchmark slicing (S25). Same result as `loc` with a mask, but shorter for multi-condition filters.

**Returns:** A filtered `DataFrame` (or `None` with the deprecated `inplace=True`).

```python
DataFrame.query(
    expr,
    *,
    parser='pandas',
    engine=None,
    local_dict=None,
    global_dict=None,
    resolvers=None,
    level=0,
    inplace=<no_default>,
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

## 1. expr — the condition

```python
df.query("model == 'llm' and confidence < 0.6")[["ticket_id", "gold", "pred", "confidence", "model"]]
```

```
   ticket_id       gold     pred  confidence model
14      T014   delivery  billing        0.51   llm
28      T027  technical  account        0.57   llm
```

Compare it with the `loc` version: same rows, more brackets:

```python
df.loc[(df["model"] == "llm") & (df["confidence"] < 0.6), ["ticket_id", "gold", "pred", "confidence", "model"]]
```

```
   ticket_id       gold     pred  confidence model
14      T014   delivery  billing        0.51   llm
28      T027  technical  account        0.57   llm
```

`@` uses a Python variable, and lists work with `in`:

```python
threshold = 0.6
langs = ["banglish"]
df.query("confidence < @threshold and lang in @langs")[["ticket_id", "lang", "confidence"]]
```

```
   ticket_id      lang  confidence
5       T006  banglish        0.55
11      T011  banglish        0.48
14      T014  banglish        0.51
```

Comparing two columns, plus a NaN check (`gold == gold` is `False` for NaN):

```python
df.query("gold != pred and gold == gold")[["ticket_id", "gold", "pred"]]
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

A column name with spaces or symbols needs backticks:

```python
df.rename(columns={"latency_ms": "latency (ms)"}).query("`latency (ms)` > 800")[["ticket_id", "latency (ms)"]]
```

```
   ticket_id  latency (ms)
9       T009         820.0
14      T014         900.0
28      T027         810.0
```

String methods work inside the expression:

```python
df.query("text.str.contains('refund', case=False)")[["ticket_id", "text"]]
```

```
   ticket_id                                text
0       T001  Refund not received for order 1043
29      T028  Refund still pending after 10 days
```

## 2. parser — pandas or python syntax

With the default `'pandas'` parser, `&`/`|` have the *same* low precedence as `and`/`or`, so you need fewer parentheses. With `'python'`, `&` binds tighter than `<`, as in normal Python, so the same string means something else and fails:

```python
df.query("confidence > 0.9 & model == 'llm'")[["ticket_id", "confidence", "model"]]
```

```
   ticket_id  confidence model
13      T013        0.93   llm
16      T015        0.94   llm
```

```python
df.query("confidence > 0.9 & model == 'llm'", parser="python")
```

```
NotImplementedError: cannot evaluate scalar only bool ops
```

## 3. engine — numexpr or python

`numexpr` compiles the expression and is faster on large frames (100k+ rows); on small frames there's no difference. Results are identical:

```python
a = df.query("confidence > 0.9", engine="numexpr")
b = df.query("confidence > 0.9", engine="python")
a.equals(b), len(a)
```

```
(True, 6)
```

## 4. local_dict / global_dict — variables from a dict

Pass variables explicitly instead of relying on what's in scope. That's useful when filters come from a config file:

```python
cfg = {"min_conf": 0.9, "m": "tfidf"}
df.query("confidence >= @min_conf and model == @m", local_dict=cfg)[["ticket_id", "confidence", "model"]]
```

```
   ticket_id  confidence  model
0       T001        0.92  tfidf
4       T005        0.95  tfidf
12      T012        0.91  tfidf
29      T028        0.96  tfidf
```

```python
df.query("confidence >= @min_conf", global_dict={"min_conf": 0.95})[["ticket_id", "confidence"]]
```

```
   ticket_id  confidence
4       T005        0.95
29      T028        0.96
```

## 5. resolvers — extra bare names

Names in `resolvers` are used *without* `@`, exactly like column names. You rarely need this; it helps when injecting a lookup table:

```python
df.query("confidence > cutoff", resolvers=[{"cutoff": 0.94}])[["ticket_id", "confidence"]]
```

```
   ticket_id  confidence
4       T005        0.95
29      T028        0.96
```

## 6. level — where @variables are looked up

When a helper function calls `query`, `@x` is looked up in the helper's own frame. `level=1` looks one frame up, in the caller:

```python
def filt(d, expr, level=0):
    return d.query(expr, level=level)

def analysis():
    cutoff = 0.95
    return filt(df, "confidence > @cutoff", level=1)[["ticket_id", "confidence"]]

analysis()
```

```
   ticket_id  confidence
29      T028        0.96
```

```python
def analysis_wrong():
    cutoff = 0.95
    return filt(df, "confidence > @cutoff")
analysis_wrong()
```

```
UndefinedVariableError: local variable 'cutoff' is not defined
```

## 7. inplace — deprecated

```python
d = df.copy()
d.query("model == 'llm'", inplace=True)
len(d)
```

```
17
Pandas4Warning: The inplace keyword in DataFrame.query is deprecated and will be removed in a future version (PDEP-8).
```

Write `d = d.query(...)` instead.

## Gotchas

- Expressions are strings, so typos in column names fail only at runtime (`UndefinedVariableError`).
- Never build `expr` from untrusted user input; prefer `loc` with masks there.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `expr` | required | the condition as a string; `@name` refers to a Python variable |
| `parser` | `'pandas'` | `'pandas'` (default; `and`/`or` allowed, sensible precedence) or `'python'` |
| `engine` | `None` | `'numexpr'` (default if installed; fast on big frames) or `'python'` |
| `local_dict` | `None` | dict of local variables for `@name` |
| `global_dict` | `None` | dict of global variables for `@name` |
| `resolvers` | `None` | extra mappings for bare names (looked up like columns) |
| `level` | `0` | how many call frames up to look for `@` variables |
| `inplace` | `<no_default>` | **deprecated in 3.1** — reassign instead |
