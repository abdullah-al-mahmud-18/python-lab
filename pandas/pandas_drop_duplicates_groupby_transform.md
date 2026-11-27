# pandas: `drop_duplicates`, `groupby`, `transform` — every parameter explained

> Written against the **pandas 3.1.1** docs. All outputs below were produced by actually running the code on pandas 3.1.1 (numpy 2.5.3).

---

## 0. The one dataset used everywhere

A small employee table (salary and bonus in thousand BDT). It was designed on purpose to contain:

- **exact duplicate rows** (rows 0 and 2: Rafi)
- **partial duplicates** (rows 1 and 4: Mina, same name/dept/city, different salary)
- **a missing group key** (row 7: Nila has `dept = None` → `NaN`)
- a column we can turn **categorical** and a pair of columns we can turn into a **MultiIndex**

```python
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "name":   ["Rafi", "Mina", "Rafi", "Tanvir", "Mina", "Sara", "Karim", "Nila"],
    "dept":   ["IT", "HR", "IT", "IT", "HR", "Sales", "Sales", None],
    "city":   ["Dhaka", "Ctg", "Dhaka", "Dhaka", "Ctg", "Dhaka", "Sylhet", "Dhaka"],
    "salary": [50, 40, 50, 65, 42, 55, 48, 45],
    "bonus":  [5, 4, 5, 8, 4, 6, 5, 3],
})
print(df)
```

```
     name   dept    city  salary  bonus
0    Rafi     IT   Dhaka      50      5
1    Mina     HR     Ctg      40      4
2    Rafi     IT   Dhaka      50      5
3  Tanvir     IT   Dhaka      65      8
4    Mina     HR     Ctg      42      4
5    Sara  Sales   Dhaka      55      6
6   Karim  Sales  Sylhet      48      5
7    Nila    NaN   Dhaka      45      3
```

---

## 1. `DataFrame.drop_duplicates`

```python
DataFrame.drop_duplicates(subset=None, *, keep='first', inplace=<no_default>, ignore_index=False)
```

**What it does:** removes rows that repeat. Two rows are "duplicates" if they have equal values in the columns you check. The **index is never compared**, only column values.

**Returns:** a new `DataFrame`, or `None` if `inplace=True`.

Only `subset` may be passed positionally; everything after `*` must be passed by keyword (`df.drop_duplicates(["name"], keep="last")` is fine, `df.drop_duplicates(["name"], "last")` is a `TypeError`).

### 1.1 Default call (no parameters)

All columns are compared. Only rows 0 and 2 match in **every** column, so row 2 is dropped. Mina's rows survive because their salaries differ.

```python
df.drop_duplicates()
```

```
     name   dept    city  salary  bonus
0    Rafi     IT   Dhaka      50      5
1    Mina     HR     Ctg      40      4
3  Tanvir     IT   Dhaka      65      8
4    Mina     HR     Ctg      42      4
5    Sara  Sales   Dhaka      55      6
6   Karim  Sales  Sylhet      48      5
7    Nila    NaN   Dhaka      45      3
```

### 1.2 `subset` — which columns decide "duplicate"

- Type: one column label, or a list of labels. Default `None` = all columns.
- Use it when only some columns define identity (e.g., "same person" = same name + dept).

**Single label:**

```python
df.drop_duplicates(subset="name")
```

```
     name   dept    city  salary  bonus
0    Rafi     IT   Dhaka      50      5
1    Mina     HR     Ctg      40      4
3  Tanvir     IT   Dhaka      65      8
5    Sara  Sales   Dhaka      55      6
6   Karim  Sales  Sylhet      48      5
7    Nila    NaN   Dhaka      45      3
```

Now both row 2 (second Rafi) and row 4 (second Mina) are gone, because only `name` is checked.

**List of labels:**

```python
df.drop_duplicates(subset=["name", "dept"])
```

Same result as above here (same output table), because in this dataset name and dept always move together. The point: a row is a duplicate only if **all listed columns** match.

**Gotcha:** columns in `subset` must be hashable. A column holding lists fails:

```python
df.assign(tags=[[1]] * 8).drop_duplicates()
```

```
TypeError: unhashable type: 'list'
```

### 1.3 `keep` — which copy survives

| Value | Meaning |
|---|---|
| `'first'` (default) | keep the first occurrence, drop later ones |
| `'last'` | keep the last occurrence, drop earlier ones |
| `False` | drop **every** row that has a duplicate (keep only truly unique rows) |

**`keep='last'`** — useful when later rows are newer data (e.g., Mina's raise from 40 to 42):

```python
df.drop_duplicates(subset=["name", "dept"], keep="last")
```

```
     name   dept    city  salary  bonus
2    Rafi     IT   Dhaka      50      5
3  Tanvir     IT   Dhaka      65      8
4    Mina     HR     Ctg      42      4
5    Sara  Sales   Dhaka      55      6
6   Karim  Sales  Sylhet      48      5
7    Nila    NaN   Dhaka      45      3
```

Rafi now comes from row 2 and Mina from row 4 (salary 42).

**`keep=False`** — useful to find people who appear exactly once:

```python
df.drop_duplicates(subset=["name", "dept"], keep=False)
```

```
     name   dept    city  salary  bonus
3  Tanvir     IT   Dhaka      65      8
5    Sara  Sales   Dhaka      55      6
6   Karim  Sales  Sylhet      48      5
7    Nila    NaN   Dhaka      45      3
```

All Rafi and all Mina rows are removed.

### 1.4 `ignore_index` — renumber the result

- `False` (default): keep original index labels (notice the gaps: 0, 1, 3, 5 …).
- `True`: relabel rows as `0, 1, …, n-1`.

```python
df.drop_duplicates(subset="name", ignore_index=True)
```

```
     name   dept    city  salary  bonus
0    Rafi     IT   Dhaka      50      5
1    Mina     HR     Ctg      40      4
2  Tanvir     IT   Dhaka      65      8
3    Sara  Sales   Dhaka      55      6
4   Karim  Sales  Sylhet      48      5
5    Nila    NaN   Dhaka      45      3
```

Equivalent to `.drop_duplicates(...).reset_index(drop=True)`.

### 1.5 `inplace` — modify the original (deprecated)

- `True`: changes the DataFrame itself and returns `None`.
- **Deprecated since pandas 3.1.0, to be removed in 4.0 (PDEP-8).** Use reassignment instead.

```python
c = df.copy()
ret = c.drop_duplicates(inplace=True)
print(ret)
```

```
None
Pandas4Warning: The inplace keyword in DataFrame.drop_duplicates is deprecated and will be removed in a future version (PDEP-8).
```

`c` now equals the output of §1.1. Preferred style:

```python
c = c.drop_duplicates()
```

### 1.6 Note on `NaN`

When comparing rows, `drop_duplicates` treats `NaN` values as **equal to each other** (two rows with `NaN` in the same column and equal everywhere else are duplicates). This is different from `NaN == NaN`, which is `False`.

---

## 2. `DataFrame.groupby`

```python
DataFrame.groupby(by=None, level=None, *, as_index=True, sort=True,
                  group_keys=True, observed=True, dropna=True)
```

**What it does:** splits rows into groups by some key, so you can then apply a function to each group and combine the results (split → apply → combine).

**Returns:** a `DataFrameGroupBy` object. It does nothing visible on its own; you call `.sum()`, `.mean()`, `.agg()`, `.transform()`, `.apply()` etc. on it.

`by` and `level` can be positional; the rest are keyword-only. Do **not** pass both `by` and `level`.

> There is no `axis` parameter in pandas 3.x (grouping columns was removed). To group columns, transpose first: `df.T.groupby(...)`.

### 2.1 `by` — what decides the groups

`by` accepts several kinds of input. All examples sum `salary`.

**(a) A column label**

```python
df.groupby("dept")["salary"].sum()
```

```
dept
HR        82
IT       165
Sales    103
Name: salary, dtype: int64
```

(IT = 50 + 50 + 65 = 165. Nila is missing — see `dropna` in §2.7.)

**(b) A list of labels** → one group per unique combination, result has a MultiIndex

```python
df.groupby(["dept", "city"])["salary"].sum()
```

```
dept   city  
HR     Ctg        82
IT     Dhaka     165
Sales  Dhaka      55
       Sylhet     48
Name: salary, dtype: int64
```

**(c) A function** → called on each **index label**; its return value is the group

```python
df.groupby(lambda i: "first4" if i < 4 else "last4")["salary"].sum()
```

```
first4    205
last4     190
Name: salary, dtype: int64
```

(Index 0–3: 50+40+50+65 = 205.)

**(d) A dict** → maps **index labels** to group names

```python
df.groupby({0: "A", 1: "B", 2: "A", 3: "B", 4: "A", 5: "B", 6: "A", 7: "B"})["salary"].sum()
```

```
A    190
B    205
Name: salary, dtype: int64
```

(A = rows 0, 2, 4, 6 = 50+50+42+48 = 190.)

**(e) A Series or array of the same length** → its values become the keys (a Series is aligned on the index first)

```python
high = (df["salary"] >= 50).rename("high_salary")
df.groupby(high)["salary"].count()
```

```
high_salary
False    4
True     4
Name: salary, dtype: int64
```

The group name comes from the Series name, so `rename` gives a readable label.

**(f) A `pd.Grouper`** → a grouping spec object (mostly used for time-based grouping with `freq=`)

```python
df.groupby(pd.Grouper(key="city"))["salary"].mean()
```

```
city
Dhaka     53.0
Ctg       41.0
Sylhet    48.0
Name: salary, dtype: float64
```

Note the order is **not** sorted: `pd.Grouper` has its own `sort` argument, which defaults to `False`. With `pd.Grouper(key="city", sort=True)` you get `Ctg, Dhaka, Sylhet`.

**(g) A tuple** is treated as **one** key (a single MultiIndex column name), not as a list of keys. Use a list for multiple keys.

### 2.2 `level` — group by index level(s)

Used when the row index is a MultiIndex. Pass level number(s) or level name(s).

```python
idx = df.set_index(["dept", "city"])

idx.groupby(level=0)["salary"].sum()          # by position
```

```
dept
HR        82
IT       165
Sales    103
Name: salary, dtype: int64
```

```python
idx.groupby(level="city")["salary"].sum()     # by name
```

```
city
Ctg        82
Dhaka     265
Sylhet     48
Name: salary, dtype: int64
```

Dhaka = 50+50+65+55+45 = 265. Nila is included here because her `NaN` is in `dept`, not in `city`.

### 2.3 `as_index` — keys in the index or as a column

- `True` (default): group keys become the result's index.
- `False`: keys stay as normal columns ("SQL-style" `GROUP BY` output). Handy before merging or saving to CSV.
- No effect on filters (`head`, `tail`, `nth`) or transformations.

```python
df.groupby("dept", as_index=False)["salary"].sum()
```

```
    dept  salary
0     HR      82
1     IT     165
2  Sales     103
```

Compare with §2.1(a), where `dept` was the index. Same as `.sum().reset_index()`.

### 2.4 `sort` — sort the group keys

- `True` (default): groups come out in sorted key order.
- `False`: groups come out in order of first appearance in the data. Can be faster.
- It never reorders rows **inside** a group. No effect on filters or transformations.

```python
df.groupby("city")["salary"].sum()               # sort=True
```

```
city
Ctg        82
Dhaka     265
Sylhet     48
Name: salary, dtype: int64
```

```python
df.groupby("city", sort=False)["salary"].sum()
```

```
city
Dhaka     265
Ctg        82
Sylhet     48
Name: salary, dtype: int64
```

Dhaka is first because row 0 is in Dhaka.

### 2.5 `group_keys` — add group keys to `apply` results

Only matters for **`.apply()`**. When your function returns a piece per group, should pandas put the group key as an extra outer index level?

- `True` (default since 2.0): yes, add the key level.
- `False`: no, return only the original row index.

**Example: centering salary within each department (returns same-shaped pieces)**

```python
df.groupby("dept", group_keys=True)[["salary"]].apply(lambda g: g - g.mean())
```

```
         salary
dept           
HR    1    -1.0
      4     1.0
IT    0    -5.0
      2    -5.0
      3    10.0
Sales 5     3.5
      6    -3.5
```

```python
df.groupby("dept", group_keys=False)[["salary"]].apply(lambda g: g - g.mean())
```

```
   salary
0    -5.0
1    -1.0
2    -5.0
3    10.0
4     1.0
5     3.5
6    -3.5
```

**Example: top earner per department (returns a subset of each group)**

```python
df.groupby("dept", group_keys=True)[["salary"]].apply(lambda g: g.nlargest(1, "salary"))
```

```
         salary
dept           
HR    4      42
IT    3      65
Sales 5      55
```

With `group_keys=False` you get the same rows indexed only by `4, 3, 5`.

> For the "same shape" case, `groupby(...).transform(...)` (§3.7) is usually the cleaner tool.

### 2.6 `observed` — unused categories (only for Categorical keys)

Only applies when a grouping key is `Categorical`. Categories can exist even when no row uses them.

- `True` (default since pandas 3.0): show only categories that actually appear.
- `False`: show every category, including empty ones.

```python
cat = df.assign(dept=pd.Categorical(df["dept"], categories=["HR", "IT", "Sales", "Finance"]))

cat.groupby("dept")["salary"].sum()                    # observed=True
```

```
dept
HR        82
IT       165
Sales    103
Name: salary, dtype: int64
```

```python
cat.groupby("dept", observed=False)["salary"].sum()
```

```
dept
HR          82
IT         165
Sales      103
Finance      0
Name: salary, dtype: int64
```

`Finance` has no employees, so its sum is `0` (for `mean` it would be `NaN`). Useful for reports that must list every category.

### 2.7 `dropna` — what to do with missing keys

- `True` (default): rows whose key is `NaN` are dropped from the result.
- `False`: `NaN` becomes its own group.

```python
df.groupby("dept", dropna=False)["salary"].sum()
```

```
dept
HR        82
IT       165
Sales    103
NaN       45
Name: salary, dtype: int64
```

Nila (45) now shows up under `NaN`. With the default `dropna=True` she silently disappears (§2.1a) — a common source of "my totals don't add up" bugs.

With transformations, `dropna=True` doesn't drop the row; it gives it `NaN`:

```python
df.groupby("dept")["salary"].transform("mean")
```

```
0    55.0
1    41.0
2    55.0
3    55.0
4    41.0
5    51.5
6    51.5
7     NaN
Name: salary, dtype: float64
```

---

## 3. `DataFrame.transform`

```python
DataFrame.transform(func, axis=0, *args, **kwargs)
```

**What it does:** applies a function and returns a result with the **same length as the input** (one output value per input value). This is the key difference from `agg`, which shrinks data (e.g., a column → one number).

**Returns:** a `DataFrame` of the same length.

**Raises:** `ValueError` if the result's length differs from the input.

For these examples we use only the numeric columns:

```python
num = df[["salary", "bonus"]]
```

### 3.1 `func` — the function to apply (required)

Four accepted forms.

**(a) A function** (lambda, your own `def`, or a NumPy ufunc)

```python
num.transform(lambda x: x * 1000)      # thousand BDT → BDT
```

```
   salary  bonus
0   50000   5000
1   40000   4000
2   50000   5000
3   65000   8000
4   42000   4000
5   55000   6000
6   48000   5000
7   45000   3000
```

```python
num.transform(np.sqrt).round(2)
```

```
   salary  bonus
0    7.07   2.24
1    6.32   2.00
2    7.07   2.24
3    8.06   2.83
4    6.48   2.00
5    7.42   2.45
6    6.93   2.24
7    6.71   1.73
```

The function must work either on the whole DataFrame or when passed column-by-column (as `DataFrame.apply` would).

**(b) A string** naming a pandas/NumPy method

```python
num.transform("cumsum")      # running total
```

```
   salary  bonus
0      50      5
1      90      9
2     140     14
3     205     22
4     247     26
5     302     32
6     350     37
7     395     40
```

**(c) A list of functions/names** → every function is applied to every column; columns become a MultiIndex `(column, function)`

```python
num.transform(["cumsum", lambda x: x - x.mean()])
```

```
  salary           bonus         
  cumsum <lambda> cumsum <lambda>
0     50    0.625      5      0.0
1     90   -9.375      9     -1.0
2    140    0.625     14      0.0
3    205   15.625     22      3.0
4    247   -7.375     26     -1.0
5    302    5.625     32      1.0
6    350   -1.375     37      0.0
7    395   -4.375     40     -2.0
```

(Mean salary = 395 / 8 = 49.375, so row 0 → 50 − 49.375 = 0.625.)

**(d) A dict** → `{column: function}`, a different function per column. Columns not in the dict are dropped.

```python
num.transform({"salary": lambda x: x * 1000, "bonus": "cumsum"})
```

```
   salary  bonus
0   50000      5
1   40000      9
2   50000     14
3   65000     22
4   42000     26
5   55000     32
6   48000     37
7   45000     40
```

Dict values can also be lists:

```python
num.transform({"salary": ["cumsum", "sqrt"]}).round(2)
```

```
  salary      
  cumsum  sqrt
0     50  7.07
1     90  6.32
2    140  7.07
3    205  8.06
4    247  6.48
5    302  7.42
6    350  6.93
7    395  6.71
```

If an object is both list-like and dict-like, it is treated as a dict.

### 3.2 `axis` — columns or rows

| Value | `func` receives | Use for |
|---|---|---|
| `0` or `'index'` (default) | each **column** (a Series going down) | per-column operations |
| `1` or `'columns'` | each **row** (a Series going across) | per-row operations |

Same function, different direction — "divide by the total":

```python
num.transform(lambda s: s / s.sum()).round(3)            # axis=0: share of column total
```

```
   salary  bonus
0   0.127  0.125
1   0.101  0.100
2   0.127  0.125
3   0.165  0.200
4   0.106  0.100
5   0.139  0.150
6   0.122  0.125
7   0.114  0.075
```

(Row 0 salary: 50 / 395 = 0.127.)

```python
num.transform(lambda s: s / s.sum(), axis=1).round(3)    # axis=1: share of the row total
```

```
   salary  bonus
0   0.909  0.091
1   0.909  0.091
2   0.909  0.091
3   0.890  0.110
4   0.913  0.087
5   0.902  0.098
6   0.906  0.094
7   0.938  0.062
```

(Row 0: 50 / (50 + 5) = 0.909.) `axis="columns"` gives the identical result.

### 3.3 `*args` — extra positional arguments for `func`

Anything after `axis` is forwarded to `func` positionally.

```python
def add_pct(x, pct):
    return x * (1 + pct / 100)

num.transform(add_pct, 0, 10)      # axis=0, then pct=10 → 10% raise
```

```
   salary  bonus
0    55.0    5.5
1    44.0    4.4
2    55.0    5.5
3    71.5    8.8
4    46.2    4.4
5    60.5    6.6
6    52.8    5.5
7    49.5    3.3
```

**Pitfall:** because `axis` comes before `*args`, the first extra positional value is taken as `axis`:

```python
num.transform(add_pct, 10)
```

```
ValueError: No axis named 10 for object type DataFrame
```

So either pass `axis` explicitly before the args, or (better) use `**kwargs`.

### 3.4 `**kwargs` — extra keyword arguments for `func`

```python
def scale(x, factor=1, offset=0):
    return x * factor + offset

num.transform(scale, factor=1000, offset=500)
```

```
   salary  bonus
0   50500   5500
1   40500   4500
2   50500   5500
3   65500   8500
4   42500   4500
5   55500   6500
6   48500   5500
7   45500   3500
```

Mixing both (`axis=0`, `factor=2` positionally, `offset=1` by keyword):

```python
num.transform(scale, 0, 2, offset=1)
```

```
   salary  bonus
0     101     11
1      81      9
2     101     11
3     131     17
4      85      9
5     111     13
6      97     11
7      91      7
```

### 3.5 When `transform` raises `ValueError`

The output must keep the input's length. Aggregations or filtering break that:

```python
num.transform("sum")                    # aggregates to 1 value per column
num.transform(lambda x: x.head(3))      # returns only 3 rows
```

```
ValueError: Function did not transform
```

Use `num.agg("sum")` for aggregations.

### 3.6 Don't mutate inside `func`

Functions that modify the object they receive (e.g., `x.iloc[0] = 0` or in-place `x += 1`) are unsupported and can give wrong results or errors. Always **return a new value**.

### 3.7 Bonus: `groupby` + `transform` (the most common real use)

`DataFrame.transform` alone works on whole columns. Combined with `groupby`, it computes a per-group value and **broadcasts it back to every row of that group**, so the result lines up with the original DataFrame. This is how you add "group statistic" columns without a merge.

All three functions together on the same dataset:

```python
out = (
    df.drop_duplicates(ignore_index=True)                       # 1. remove exact duplicate (Rafi)
      .assign(
          dept_avg=lambda d: d.groupby("dept")["salary"].transform("mean"),      # 2. per-dept mean on every row
          diff=lambda d: d["salary"] - d.groupby("dept")["salary"].transform("mean"),  # 3. distance from dept mean
      )
)
print(out)
```

```
     name   dept    city  salary  bonus  dept_avg  diff
0    Rafi     IT   Dhaka      50      5      57.5  -7.5
1    Mina     HR     Ctg      40      4      41.0  -1.0
2  Tanvir     IT   Dhaka      65      8      57.5   7.5
3    Mina     HR     Ctg      42      4      41.0   1.0
4    Sara  Sales   Dhaka      55      6      51.5   3.5
5   Karim  Sales  Sylhet      48      5      51.5  -3.5
6    Nila    NaN   Dhaka      45      3       NaN   NaN
```

After dropping the duplicate Rafi, IT's mean changes from 55.0 (§2.7) to (50 + 65) / 2 = 57.5. That's a good example of why you deduplicate **before** computing group statistics. Nila gets `NaN` because of `dropna=True`; use `groupby("dept", dropna=False)` to give her her own group.

---

## Quick reference

| Function | Parameter | Default | One-line meaning |
|---|---|---|---|
| `drop_duplicates` | `subset` | `None` (all cols) | columns that define a duplicate |
| | `keep` | `'first'` | which copy survives: `'first'`, `'last'`, `False` (none) |
| | `inplace` | `False` | modify in place; **deprecated in 3.1** |
| | `ignore_index` | `False` | renumber result 0…n-1 |
| `groupby` | `by` | `None` | label / list / function / dict / Series / `Grouper` |
| | `level` | `None` | group by MultiIndex level(s) |
| | `as_index` | `True` | keys as index (`True`) or as columns (`False`) |
| | `sort` | `True` | sort group keys |
| | `group_keys` | `True` | add key level to `apply` results |
| | `observed` | `True` (since 3.0) | hide unused categorical categories |
| | `dropna` | `True` | drop `NaN` keys (`False` = make `NaN` a group) |
| `transform` | `func` | required | function / string / list / dict |
| | `axis` | `0` | `0` = per column, `1` = per row |
| | `*args` | — | extra positional args for `func` (come after `axis`!) |
| | `**kwargs` | — | extra keyword args for `func` |
