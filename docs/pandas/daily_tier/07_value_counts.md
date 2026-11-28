# `Series.value_counts`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.Series.value_counts.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Counts how many times each distinct value appears, sorted from most to least common.

**Where you'll use it in the ladder:** Label distribution and class imbalance (S1: "85% billing" → report macro-F1), error-type counts in failure taxonomies (S17), language mix in Bangla data (S32).

**Returns:** A `Series`: index = distinct values, values = counts (or proportions). Its name is `count` (or `proportion`).

```python
Series.value_counts(normalize=False, sort=True, ascending=False, bins=None, dropna=True)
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

## 1. Default

```python
df['gold'].value_counts()
```

```
gold
billing      11
account       8
delivery      6
technical     5
Name: count, dtype: int64
```

That's 30 values: the 2 unlabelled tickets (`NaN`) are not counted by default.

## 2. normalize — proportions

Class balance at a glance. This is the number that tells you whether accuracy is meaningful:

```python
df['gold'].value_counts(normalize=True).round(3)
```

```
gold
billing      0.367
account      0.267
delivery     0.200
technical    0.167
Name: proportion, dtype: float64
```

## 3. dropna — count missing values too

```python
df['gold'].value_counts(dropna=False)
```

```
gold
billing      11
account       8
delivery      6
technical     5
NaN           2
Name: count, dtype: int64
```

With `normalize=True`, `dropna` also changes the denominator (32 instead of 30):

```python
df['gold'].value_counts(normalize=True, dropna=False).round(3)
```

```
gold
billing      0.344
account      0.250
delivery     0.188
technical    0.156
NaN          0.062
Name: proportion, dtype: float64
```

## 4. sort / ascending — order

```python
df['pred'].value_counts(ascending=True)
```

```
pred
technical     6
delivery      7
account       8
billing      11
Name: count, dtype: int64
```

`sort=False` keeps the order in which values first appear:

```python
df['pred'].value_counts(sort=False)
```

```
pred
billing      11
delivery      7
account       8
technical     6
Name: count, dtype: int64
```

To order by label instead of count, sort the index afterwards:

```python
df['pred'].value_counts().sort_index()
```

```
pred
account       8
billing      11
delivery      7
technical     6
Name: count, dtype: int64
```

## 5. bins — numeric histograms

`bins=n` splits the numeric range into n equal-width intervals. It's a quick confidence histogram; the intervals print as `(low, high]`:

```python
df['confidence'].value_counts(bins=4, sort=False)
```

```
(0.479, 0.6]     7
(0.6, 0.72]      6
(0.72, 0.84]     8
(0.84, 0.96]    11
Name: count, dtype: int64
```

For bins you choose (e.g. calibration buckets), use `pd.cut` (file 45) and then `value_counts`.

## 6. Patterns you'll use

Counting **combinations**: `DataFrame.value_counts` counts row tuples, which is the long-form confusion matrix:

```python
df.value_counts(['gold', 'pred']).head(6)
```

```
gold       pred     
billing    billing      9
account    account      7
delivery   delivery     5
technical  technical    3
billing    delivery     1
           technical    1
Name: count, dtype: int64
```

Errors only: which mistakes are most common?

```python
df.loc[df['gold'] != df['pred']].value_counts(['gold', 'pred'])
```

```
gold       pred     
billing    delivery     1
           technical    1
delivery   billing      1
account    technical    1
technical  billing      1
           account      1
Name: count, dtype: int64
```

That's the 6 real errors. But the filter itself kept **8** rows: `!=` is `True` when `gold` is NaN, so the 2 unlabelled tickets passed it, and `value_counts` hid them only because `dropna=True`. Anything that counts rows directly, like `len()` or an error rate, would be wrong:

```python
len(df.loc[df['gold'] != df['pred']]), len(df.loc[df['gold'].notna() & (df['gold'] != df['pred'])])
```

```
(8, 6)
```

## Gotchas

- `df['col'].value_counts()` vs `df.value_counts(['a', 'b'])`: the first counts single values, the second counts combinations.
- Comparisons with NaN are always unequal (`NaN != 'x'` is `True`), so exclude unlabelled rows before computing error counts.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `normalize` | `False` | return proportions (sum to 1) instead of counts |
| `sort` | `True` | sort by frequency (`False` = order of first appearance) |
| `ascending` | `False` | least common first |
| `bins` | `None` | for numeric data: count values in this many equal-width bins |
| `dropna` | `True` | `False` = also count missing values |
