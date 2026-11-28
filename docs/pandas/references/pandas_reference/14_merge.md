# `DataFrame.merge`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.merge.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Joins two DataFrames on key columns or indexes, like SQL `JOIN`.

**Where you'll use it in the ladder:** Joining predictions with gold labels (S1/S5), judge scores with answers (S11), run results with config tables, and cost data with tenant lookups (S20).

**Returns:** A new `DataFrame`.

```python
DataFrame.merge(
    right,
    how='inner',
    on=None,
    left_on=None,
    right_on=None,
    left_index=False,
    right_index=False,
    sort=False,
    suffixes=('_x', '_y'),
    copy=<no_default>,
    indicator=False,
    validate=None,
)
```

Examples join `df` (tickets) with `teams` (a 4-row lookup: label → team, SLA). Note the mismatch on purpose: `teams` has **no** `technical` row but has an extra `returns` row.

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

## 1. right / left_on / right_on — what to join on

```python
teams
```

```
      label       team  sla_hours
0   billing    Finance         24
1  delivery  Logistics         48
2   account    Support         12
3   returns  Warehouse         72
```

The key names differ (`pred` vs `label`), so use `left_on`/`right_on`. Both key columns are kept:

```python
df.merge(teams, left_on="pred", right_on="label")[["ticket_id", "pred", "label", "team", "sla_hours"]].head(4)
```

```
  ticket_id      pred     label       team  sla_hours
0      T001   billing   billing    Finance         24
1      T002  delivery  delivery  Logistics         48
2      T003   account   account    Support         12
3      T005   billing   billing    Finance         24
```

## 2. on — same key name on both sides

```python
routed = df[["ticket_id", "pred"]].rename(columns={"pred": "label"})
routed.merge(teams, on="label").head(3)
```

```
  ticket_id     label       team  sla_hours
0      T001   billing    Finance         24
1      T002  delivery  Logistics         48
2      T003   account    Support         12
```

Without `on`, pandas joins on **all** columns with the same name. That's convenient, but it's a classic silent bug when an extra shared column (`created_at`, `id`) sneaks in.

## 3. how — which rows survive

```python
r = routed.drop_duplicates()
for h in ["inner", "left", "right", "outer"]:
    out = r.merge(teams, on="label", how=h)
    print(f"{h:6} rows={len(out):2}  labels={sorted(out['label'].unique())}")
```

```
inner  rows=24  labels=['account', 'billing', 'delivery']
left   rows=30  labels=['account', 'billing', 'delivery', 'technical']
right  rows=25  labels=['account', 'billing', 'delivery', 'returns']
outer  rows=31  labels=['account', 'billing', 'delivery', 'returns', 'technical']
```

`left` keeps every ticket. `technical` tickets get NaN for team, which is exactly the routing gap you want to find:

```python
r.merge(teams, on="label", how="left").query("team.isna()")
```

```
   ticket_id      label team  sla_hours
3       T004  technical  NaN        NaN
10      T011  technical  NaN        NaN
12      T013  technical  NaN        NaN
15      T016  technical  NaN        NaN
20      T021  technical  NaN        NaN
29      T030  technical  NaN        NaN
```

`right` / `outer` also keep `returns`, a team with no tickets:

```python
r.merge(teams, on="label", how="outer").tail(2)
```

```
   ticket_id      label team  sla_hours
29      T021  technical  NaN        NaN
30      T030  technical  NaN        NaN
```

**New in pandas 3.0:** `left_anti` returns only left rows with **no** match, which answers "which tickets have no team?" directly. `right_anti` is the mirror:

```python
r.merge(teams, on="label", how="left_anti")
```

```
   ticket_id      label team  sla_hours
3       T004  technical  NaN        NaN
10      T011  technical  NaN        NaN
12      T013  technical  NaN        NaN
15      T016  technical  NaN        NaN
20      T021  technical  NaN        NaN
29      T030  technical  NaN        NaN
```

```python
r.merge(teams, on="label", how="right_anti")
```

```
   ticket_id    label       team  sla_hours
24       NaN  returns  Warehouse         72
```

`cross` is the Cartesian product, every pair. It's useful for building an experiment grid (models × prompts):

```python
models = pd.DataFrame({"model": ["tfidf", "llm"]})
prompts = pd.DataFrame({"prompt": ["zero-shot", "5-shot", "5-shot+CoT"]})
models.merge(prompts, how="cross")
```

```
   model      prompt
0  tfidf   zero-shot
1  tfidf      5-shot
2  tfidf  5-shot+CoT
3    llm   zero-shot
4    llm      5-shot
5    llm  5-shot+CoT
```

## 4. indicator — where did each row come from

```python
r.merge(teams, on="label", how="outer", indicator=True)["_merge"].value_counts()
```

```
_merge
both          24
left_only      6
right_only     1
Name: count, dtype: int64
```

Pass a string to name the column:

```python
r.merge(teams, on="label", how="outer", indicator="source").drop_duplicates("label")[["label", "team", "source"]]
```

```
        label       team      source
0     account    Support        both
7     billing    Finance        both
17   delivery  Logistics        both
24    returns  Warehouse  right_only
25  technical        NaN   left_only
```

## 5. validate — catch duplicate keys

Joining predictions to gold labels should be 1:1. `df` has duplicate `ticket_id`s (T007 twice, T015 twice), and `validate` catches that before it silently multiplies rows:

```python
gold = df[["ticket_id", "gold"]].drop_duplicates()
preds = df[["ticket_id", "pred", "model"]]
preds.merge(gold, on="ticket_id", validate="1:1")
```

```
MergeError: Merge keys are not unique in left dataset; not a one-to-one merge
```

```python
len(preds.merge(gold, on="ticket_id", validate="m:1"))
```

```
32
```

Without deduplication the row count grows: each of the two T007 rows matches two gold rows, giving 4:

```python
len(df.merge(df[["ticket_id", "gold"]], on="ticket_id"))
```

```
36
```

## 6. suffixes — overlapping column names

Compare two models on the same tickets. Both frames have a `pred` column:

```python
a = df[df["model"] == "tfidf"][["ticket_id", "pred"]]
b = df[df["model"] == "llm"][["ticket_id", "pred"]]
pd.merge(a, b, on="ticket_id", how="outer").head(3)
```

```
  ticket_id   pred_x    pred_y
0      T001  billing       NaN
1      T002      NaN  delivery
2      T003      NaN   account
```

```python
pd.merge(a, b, on="ticket_id", how="outer", suffixes=("_tfidf", "_llm")).query("pred_tfidf == pred_tfidf and pred_llm == pred_llm")
```

```
   ticket_id pred_tfidf pred_llm
15      T015    billing  billing
```

Only T015 was scored by both models, so it's the only row with two predictions.

## 7. left_index / right_index — join on the index

```python
team_by_label = teams.set_index("label")
r.merge(team_by_label, left_on="label", right_index=True).head(3)
```

```
  ticket_id     label       team  sla_hours
0      T001   billing    Finance         24
1      T002  delivery  Logistics         48
2      T003   account    Support         12
```

```python
acc = df[df.gold.notna()].assign(c=lambda d: d.gold == d.pred).groupby("pred")["c"].mean().rename("acc")
team_by_label.merge(acc, left_index=True, right_index=True)
```

```
               team  sla_hours       acc
label                                   
billing     Finance         24  0.818182
delivery  Logistics         48  0.833333
account     Support         12  0.875000
```

## 8. sort — order of the result

```python
r.merge(teams, on="label", how="left", sort=True)[["ticket_id", "label"]].head(4)
```

```
  ticket_id    label
0      T003  account
1      T007  account
2      T012  account
3      T019  account
```

## 9. copy — deprecated

Under Copy-on-Write (pandas 3) `copy` does nothing and is deprecated:

```python
len(r.merge(teams, on="label", copy=False))
```

```
24
Pandas4Warning: The copy keyword is deprecated and will be removed in a future version. Copy-on-Write is active in pandas since 3.0 which utilizes a lazy copy mechanism that defers copies until necessary. Use .copy() to make an eager copy if necessary.
```

## Gotchas

- Always check `len()` before and after a merge. An unexpected increase means duplicate keys; use `validate=`.
- Key dtypes must match: `'5'` (str) does not match `5` (int). Cast first.
- `df.join(other)` is a shortcut for index-based merges; `merge` covers everything.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `right` | required | the other DataFrame (or a named Series) |
| `how` | `'inner'` | `'inner'`, `'left'`, `'right'`, `'outer'`, `'cross'`, `'left_anti'`, `'right_anti'` |
| `on` | `None` | key column(s) present in both frames |
| `left_on` | `None` | key column(s) in the left frame (when names differ) |
| `right_on` | `None` | key column(s) in the right frame |
| `left_index` | `False` | use the left frame's index as the key |
| `right_index` | `False` | use the right frame's index as the key |
| `sort` | `False` | sort the result by the keys |
| `suffixes` | `('_x', '_y')` | added to overlapping non-key column names |
| `copy` | `<no_default>` | **deprecated** — no effect under Copy-on-Write |
| `indicator` | `False` | add a `_merge` column: `left_only` / `right_only` / `both` |
| `validate` | `None` | check key uniqueness: `'1:1'`, `'1:m'`, `'m:1'`, `'m:m'` |
