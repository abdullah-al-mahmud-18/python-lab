# pandas: `drop_duplicates`, `groupby`, `transform` — every parameter explained

> Written against the **pandas 3.1.1** docs. Every output below comes from running the code on pandas 3.1.1 (numpy 2.5.3).
>
> When a result is long (around 30 rows), the output is trimmed with `.head()`, or it shows only the rows that changed. Each block says which one.

---

## 0. The one dataset used everywhere

A 30-row employee table (salary and bonus in thousand BDT). It contains, on purpose:

| Trap | Rows | Used to show |
|---|---|---|
| **Exact duplicate rows** | Rafi (0, 2), Sara (5, 14), Karim (6, 27) | `drop_duplicates` default |
| **Same person, different salary** | Mina (1, 4: 40 → 42), Tanvir (3, 20: 65 → 68) | `subset`, `keep` |
| **Same name, different person** | Jui in IT (9) and Jui in Sales (25) | `subset='name'` vs `['name','dept']` |
| **Missing department** | Nila (7), Shanto (17) | `dropna` |
| 4 departments × 3 cities | — | `groupby` by list, `level` |

```python
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "name": ["Rafi", "Mina", "Rafi", "Tanvir", "Mina", "Sara", "Karim", "Nila", "Arif", "Jui",
             "Sabbir", "Tania", "Hasan", "Rumi", "Sara", "Faisal", "Lima", "Shanto", "Nabil", "Priya",
             "Tanvir", "Mitu", "Rakib", "Sumi", "Jamal", "Jui", "Omar", "Karim", "Ruma", "Zahid"],
    "dept": ["IT", "HR", "IT", "IT", "HR", "Sales", "Sales", None, "Finance", "IT",
             "HR", "Sales", "Finance", "IT", "Sales", "Sales", "HR", None, "IT", "Finance",
             "IT", "HR", "Sales", "Finance", "IT", "Sales", "HR", "Sales", "Finance", "IT"],
    "city": ["Dhaka", "Ctg", "Dhaka", "Dhaka", "Ctg", "Dhaka", "Sylhet", "Dhaka", "Ctg", "Sylhet",
             "Dhaka", "Ctg", "Dhaka", "Ctg", "Dhaka", "Sylhet", "Sylhet", "Ctg", "Dhaka", "Sylhet",
             "Dhaka", "Ctg", "Dhaka", "Ctg", "Sylhet", "Ctg", "Dhaka", "Sylhet", "Dhaka", "Ctg"],
    "salary": [50, 40, 50, 65, 42, 55, 48, 45, 70, 58,
               38, 52, 75, 61, 55, 47, 41, 44, 72, 66,
               68, 39, 53, 69, 57, 50, 43, 48, 71, 63],
    "bonus": [5, 4, 5, 8, 4, 6, 5, 3, 9, 6,
              3, 5, 10, 7, 6, 4, 4, 3, 9, 8,
              8, 3, 5, 8, 6, 5, 4, 5, 9, 7],
})
print(df)
```

```
      name     dept    city  salary  bonus
0     Rafi       IT   Dhaka      50      5
1     Mina       HR     Ctg      40      4
2     Rafi       IT   Dhaka      50      5
3   Tanvir       IT   Dhaka      65      8
4     Mina       HR     Ctg      42      4
5     Sara    Sales   Dhaka      55      6
6    Karim    Sales  Sylhet      48      5
7     Nila      NaN   Dhaka      45      3
8     Arif  Finance     Ctg      70      9
9      Jui       IT  Sylhet      58      6
10  Sabbir       HR   Dhaka      38      3
11   Tania    Sales     Ctg      52      5
12   Hasan  Finance   Dhaka      75     10
13    Rumi       IT     Ctg      61      7
14    Sara    Sales   Dhaka      55      6
15  Faisal    Sales  Sylhet      47      4
16    Lima       HR  Sylhet      41      4
17  Shanto      NaN     Ctg      44      3
18   Nabil       IT   Dhaka      72      9
19   Priya  Finance  Sylhet      66      8
20  Tanvir       IT   Dhaka      68      8
21    Mitu       HR     Ctg      39      3
22   Rakib    Sales   Dhaka      53      5
23    Sumi  Finance     Ctg      69      8
24   Jamal       IT  Sylhet      57      6
25     Jui    Sales     Ctg      50      5
26    Omar       HR   Dhaka      43      4
27   Karim    Sales  Sylhet      48      5
28    Ruma  Finance   Dhaka      71      9
29   Zahid       IT     Ctg      63      7
```

**Helper used in §1** to show only the rows a call removed:

```python
def dropped(result):
    return df.loc[df.index.difference(result.index)]
```

It takes the original index, subtracts the result's index, and returns the missing rows.

---

## 1. `DataFrame.drop_duplicates`

```python
DataFrame.drop_duplicates(subset=None, *, keep='first', inplace=<no_default>, ignore_index=False)
```

**What it does:** it removes rows that repeat. Two rows are duplicates when their values are equal in the columns being checked. The **index is never compared**, only the column values.

**Returns:** a new `DataFrame`, or `None` if `inplace=True`.

Only `subset` can be passed positionally. Everything after `*` must be passed by keyword: `df.drop_duplicates(["name"], keep="last")` works, but `df.drop_duplicates(["name"], "last")` raises `TypeError`.

### 1.1 Default call (no parameters)

All columns are compared, so only the three exact duplicates go (rows 2, 14, 27). Mina and Tanvir survive because their salaries differ. Both Juis survive because their dept, city and salary differ.

```python
r = df.drop_duplicates()
print(r.shape)
print(r)
```

```
(27, 5)
      name     dept    city  salary  bonus
0     Rafi       IT   Dhaka      50      5
1     Mina       HR     Ctg      40      4
3   Tanvir       IT   Dhaka      65      8
4     Mina       HR     Ctg      42      4
5     Sara    Sales   Dhaka      55      6
6    Karim    Sales  Sylhet      48      5
7     Nila      NaN   Dhaka      45      3
8     Arif  Finance     Ctg      70      9
9      Jui       IT  Sylhet      58      6
10  Sabbir       HR   Dhaka      38      3
11   Tania    Sales     Ctg      52      5
12   Hasan  Finance   Dhaka      75     10
13    Rumi       IT     Ctg      61      7
15  Faisal    Sales  Sylhet      47      4
16    Lima       HR  Sylhet      41      4
17  Shanto      NaN     Ctg      44      3
18   Nabil       IT   Dhaka      72      9
19   Priya  Finance  Sylhet      66      8
20  Tanvir       IT   Dhaka      68      8
21    Mitu       HR     Ctg      39      3
22   Rakib    Sales   Dhaka      53      5
23    Sumi  Finance     Ctg      69      8
24   Jamal       IT  Sylhet      57      6
25     Jui    Sales     Ctg      50      5
26    Omar       HR   Dhaka      43      4
28    Ruma  Finance   Dhaka      71      9
29   Zahid       IT     Ctg      63      7
```

```python
print(dropped(r))
```

```
     name   dept    city  salary  bonus
2    Rafi     IT   Dhaka      50      5
14   Sara  Sales   Dhaka      55      6
27  Karim  Sales  Sylhet      48      5
```

Want to see every row involved in a duplicate *before* dropping? Use `df[df.duplicated(keep=False)]`:

```
     name   dept    city  salary  bonus
0    Rafi     IT   Dhaka      50      5
2    Rafi     IT   Dhaka      50      5
5    Sara  Sales   Dhaka      55      6
6   Karim  Sales  Sylhet      48      5
14   Sara  Sales   Dhaka      55      6
27  Karim  Sales  Sylhet      48      5
```

### 1.2 `subset` — which columns decide "duplicate"

- Type: one column label, or a list of labels. The default `None` means all columns.
- Use it when only some columns define identity. Example: "same employee" means same name and same dept, even if the salary changed.

**Single label** — compares only `name`:

```python
r = df.drop_duplicates(subset="name")
print(r.shape)
print(dropped(r))
```

```
(24, 5)
      name   dept    city  salary  bonus
2     Rafi     IT   Dhaka      50      5
4     Mina     HR     Ctg      42      4
14    Sara  Sales   Dhaka      55      6
20  Tanvir     IT   Dhaka      68      8
25     Jui  Sales     Ctg      50      5
27   Karim  Sales  Sylhet      48      5
```

**Watch row 25:** Jui from Sales was removed only because an IT employee is also called Jui. That's a bug if they are different people.

**List of labels** — a row counts as a duplicate only if **all** the listed columns match:

```python
r = df.drop_duplicates(subset=["name", "dept"])
print(r.shape)
print(dropped(r))
```

```
(25, 5)
      name   dept    city  salary  bonus
2     Rafi     IT   Dhaka      50      5
4     Mina     HR     Ctg      42      4
14    Sara  Sales   Dhaka      55      6
20  Tanvir     IT   Dhaka      68      8
27   Karim  Sales  Sylhet      48      5
```

Now the Sales Jui is kept. Mina's and Tanvir's second rows are still dropped, because name + dept match even though salary differs.

**Gotcha:** the columns being compared must be hashable. A column of lists fails:

```python
df.assign(tags=[[1]] * 30).drop_duplicates()
```

```
TypeError: unhashable type: 'list'
```

### 1.3 `keep` — which copy survives

| Value | Meaning |
|---|---|
| `'first'` (default) | keep the first occurrence, drop the later ones |
| `'last'` | keep the last occurrence, drop the earlier ones |
| `False` | drop **every** row that has a duplicate, keeping only rows that appear once |

Side-by-side on just Mina and Tanvir, to make the difference visible:

```python
mt = df[df["name"].isin(["Mina", "Tanvir"])]
mt.drop_duplicates(subset=["name", "dept"])                 # keep='first'
```

```
     name dept   city  salary  bonus
1    Mina   HR    Ctg      40      4
3  Tanvir   IT  Dhaka      65      8
```

```python
mt.drop_duplicates(subset=["name", "dept"], keep="last")
```

```
      name dept   city  salary  bonus
4     Mina   HR    Ctg      42      4
20  Tanvir   IT  Dhaka      68      8
```

If later rows hold newer data (salary raises here), `keep='last'` keeps the up-to-date record.

**`keep='last'` on the full dataset** — the rows removed are now the *earlier* copies:

```python
r = df.drop_duplicates(subset=["name", "dept"], keep="last")
print(r.shape)
print(dropped(r))
```

```
(25, 5)
     name   dept    city  salary  bonus
0    Rafi     IT   Dhaka      50      5
1    Mina     HR     Ctg      40      4
3  Tanvir     IT   Dhaka      65      8
5    Sara  Sales   Dhaka      55      6
6   Karim  Sales  Sylhet      48      5
```

**`keep=False`** — removes every row that repeats, so you see who appears exactly once:

```python
r = df.drop_duplicates(subset=["name", "dept"], keep=False)
print(r.shape)
print(dropped(r))
```

```
(20, 5)
      name   dept    city  salary  bonus
0     Rafi     IT   Dhaka      50      5
1     Mina     HR     Ctg      40      4
2     Rafi     IT   Dhaka      50      5
3   Tanvir     IT   Dhaka      65      8
4     Mina     HR     Ctg      42      4
5     Sara  Sales   Dhaka      55      6
6    Karim  Sales  Sylhet      48      5
14    Sara  Sales   Dhaka      55      6
20  Tanvir     IT   Dhaka      68      8
27   Karim  Sales  Sylhet      48      5
```

All 10 rows belonging to the 5 repeated people are gone, leaving 20 rows.

### 1.4 `ignore_index` — renumber the result

- `False` (default): keeps the original index labels, so there are gaps where rows were removed.
- `True`: relabels the rows `0, 1, …, n-1`.

```python
df.drop_duplicates(subset="name").head(6)                    # ignore_index=False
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

```python
r = df.drop_duplicates(subset="name", ignore_index=True)
r.head(6)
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

```python
r.tail(3)                                                    # last label is 23 (24 rows)
```

```
     name     dept   city  salary  bonus
21   Omar       HR  Dhaka      43      4
22   Ruma  Finance  Dhaka      71      9
23  Zahid       IT    Ctg      63      7
```

Without `ignore_index`, those same three rows would be labelled 26, 28, 29. This is equivalent to `.drop_duplicates(...).reset_index(drop=True)`.

### 1.5 `inplace` — modify the original (deprecated)

- `True`: changes the DataFrame itself and returns `None`.
- **Deprecated since pandas 3.1.0, to be removed in 4.0 (PDEP-8).** Use reassignment instead.

```python
c = df.copy()
ret = c.drop_duplicates(inplace=True)
print(ret, c.shape)
```

```
None (27, 5)
Pandas4Warning: The inplace keyword in DataFrame.drop_duplicates is deprecated and will be removed in a future version (PDEP-8).
```

Preferred style:

```python
c = c.drop_duplicates()
```

### 1.6 Note on `NaN`

When comparing rows, `drop_duplicates` treats `NaN` values as **equal to each other**. Two rows with `NaN` in the same column and equal values everywhere else count as duplicates, even though `NaN == NaN` is `False`. Nila and Shanto both have `NaN` dept, but they differ in every other column, so both are kept.

---

## 2. `DataFrame.groupby`

```python
DataFrame.groupby(by=None, level=None, *, as_index=True, sort=True,
                  group_keys=True, observed=True, dropna=True)
```

**What it does:** it splits rows into groups by a key, so you can apply a function to each group and combine the results (split → apply → combine).

**Returns:** a `DataFrameGroupBy` object. It shows nothing by itself; you call `.sum()`, `.mean()`, `.agg()`, `.transform()`, `.apply()` and so on, on it.

`by` and `level` can be passed positionally; the rest are keyword-only. Do **not** pass both `by` and `level`.

> pandas 3.x has no `axis` parameter (grouping columns was removed). To group columns, transpose first: `df.T.groupby(...)`.

### 2.1 `by` — what decides the groups

`by` accepts several kinds of input. The examples below aggregate `salary`.

**(a) A column label**

```python
df.groupby("dept")["salary"].sum()
```

```
dept
Finance    351
HR         243
IT         544
Sales      408
Name: salary, dtype: int64
```

IT = 50+50+65+58+61+72+68+57+63 = 544. The two employees with `NaN` dept are missing; see `dropna` in §2.7.

**(b) A list of labels** → one group per unique combination, and the result has a MultiIndex

```python
df.groupby(["dept", "city"])["salary"].sum()
```

```
dept     city  
Finance  Ctg       139
         Dhaka     146
         Sylhet     66
HR       Ctg       121
         Dhaka      81
         Sylhet     41
IT       Ctg       124
         Dhaka     305
         Sylhet    115
Sales    Ctg       102
         Dhaka     163
         Sylhet    143
Name: salary, dtype: int64
```

**(c) A function** → it is called on each **index label**, and its return value is the group name

```python
df.groupby(lambda i: "rows_0_14" if i < 15 else "rows_15_29")["salary"].sum()
```

```
rows_0_14     804
rows_15_29    831
Name: salary, dtype: int64
```

**(d) A dict** → maps **index labels** to group names

```python
df.groupby({i: ("even" if i % 2 == 0 else "odd") for i in df.index})["salary"].sum()
```

```
even    833
odd     802
Name: salary, dtype: int64
```

(804 + 831 = 833 + 802 = 1635, the total salary.)

**(e) A Series or array of the same length** → its values become the keys. A Series is aligned on the index first.

```python
high = (df["salary"] >= 50).rename("high_salary")
df.groupby(high)["salary"].count()
```

```
high_salary
False    11
True     19
Name: salary, dtype: int64
```

The group name comes from the Series name; `rename` gives it a readable label.

**(f) A `pd.Grouper`** → a grouping spec object, mostly used for time-based grouping with `freq=`

```python
df.groupby(pd.Grouper(key="city"))["salary"].mean().round(2)
```

```
city
Dhaka     56.92
Ctg       53.00
Sylhet    52.14
Name: salary, dtype: float64
```

The order is **not** sorted: `pd.Grouper` has its own `sort` argument, which defaults to `False`. Pass it to sort:

```python
df.groupby(pd.Grouper(key="city", sort=True))["salary"].mean().round(2)
```

```
city
Ctg       53.00
Dhaka     56.92
Sylhet    52.14
Name: salary, dtype: float64
```

**(g) A tuple** is treated as **one** key (a single MultiIndex column name), not as a list of keys. Use a list for multiple keys.

### 2.2 `level` — group by index level(s)

Use it when the row index is a MultiIndex. Pass level number(s) or level name(s).

```python
idx = df.set_index(["dept", "city"])
idx.head()
```

```
              name  salary  bonus
dept city                        
IT   Dhaka    Rafi      50      5
HR   Ctg      Mina      40      4
IT   Dhaka    Rafi      50      5
     Dhaka  Tanvir      65      8
HR   Ctg      Mina      42      4
```

**By position:**

```python
idx.groupby(level=0)["salary"].sum()
```

```
dept
Finance    351
HR         243
IT         544
Sales      408
Name: salary, dtype: int64
```

**By name:**

```python
idx.groupby(level="city")["salary"].sum()
```

```
city
Ctg       530
Dhaka     740
Sylhet    365
Name: salary, dtype: int64
```

530 + 740 + 365 = 1635, so Nila and Shanto **are** included here: their `NaN` is in `dept`, not in `city`.

**Several levels** (`level=["dept", "city"]`) gives the same 12-row result as §2.1(b).

### 2.3 `as_index` — keys in the index or as columns

- `True` (default): the group keys become the result's index (see §2.1a).
- `False`: the keys stay as normal columns ("SQL-style" `GROUP BY` output). Handy before a merge or saving to CSV.
- No effect on filters (`head`, `tail`, `nth`) or transformations.

```python
df.groupby("dept", as_index=False)["salary"].sum()
```

```
      dept  salary
0  Finance     351
1       HR     243
2       IT     544
3    Sales     408
```

With multiple keys, you get one column per key instead of a MultiIndex:

```python
df.groupby(["dept", "city"], as_index=False)["salary"].sum()
```

```
       dept    city  salary
0   Finance     Ctg     139
1   Finance   Dhaka     146
2   Finance  Sylhet      66
3        HR     Ctg     121
4        HR   Dhaka      81
5        HR  Sylhet      41
6        IT     Ctg     124
7        IT   Dhaka     305
8        IT  Sylhet     115
9     Sales     Ctg     102
10    Sales   Dhaka     163
11    Sales  Sylhet     143
```

This is the same as `.sum().reset_index()`.

### 2.4 `sort` — sort the group keys

- `True` (default): groups come out in sorted key order.
- `False`: groups come out in the order they first appear in the data. This can be faster.
- It never reorders rows **inside** a group, and it has no effect on filters or transformations.

```python
df.groupby("dept")["salary"].sum()                 # sort=True → alphabetical
```

```
dept
Finance    351
HR         243
IT         544
Sales      408
Name: salary, dtype: int64
```

```python
df.groupby("dept", sort=False)["salary"].sum()     # order of first appearance
```

```
dept
IT         544
HR         243
Sales      408
Finance    351
Name: salary, dtype: int64
```

IT comes first because row 0 is IT, then HR (row 1), Sales (row 5), Finance (row 8).

### 2.5 `group_keys` — add group keys to `apply` results

This only matters for **`.apply()`**. When your function returns a piece per group, should pandas add the group key as an extra outer index level?

- `True` (default since 2.0): yes, add the key level.
- `False`: no, keep only the original row index.

**Example 1: centering salary within each department** (each piece has the same shape as its group; first 8 rows shown)

```python
df.groupby("dept", group_keys=True)[["salary"]].apply(lambda g: g - g.mean()).round(2).head(8)
```

```
            salary
dept              
Finance 8     -0.2
        12     4.8
        19    -4.2
        23    -1.2
        28     0.8
HR      1     -0.5
        4      1.5
        10    -2.5
```

(Finance mean = 70.2, so row 8 is 70 − 70.2 = −0.2.)

```python
df.groupby("dept", group_keys=False)[["salary"]].apply(lambda g: g - g.mean()).round(2).head(8)
```

```
   salary
0  -10.44
1   -0.50
2  -10.44
3    4.56
4    1.50
5    4.00
6   -3.00
8   -0.20
```

With `False`, the rows go back to their original index order (row 7 is missing because its dept is `NaN`).

**Example 2: top 2 earners per department** (the function returns a subset of each group)

```python
df.groupby("dept", group_keys=True)[["name", "salary"]].apply(lambda g: g.nlargest(2, "salary"))
```

```
              name  salary
dept                      
Finance 12   Hasan      75
        28    Ruma      71
HR      26    Omar      43
        4     Mina      42
IT      18   Nabil      72
        20  Tanvir      68
Sales   5     Sara      55
        14    Sara      55
```

```python
df.groupby("dept", group_keys=False)[["name", "salary"]].apply(lambda g: g.nlargest(2, "salary"))
```

```
      name  salary
12   Hasan      75
28    Ruma      71
26    Omar      43
4     Mina      42
18   Nabil      72
20  Tanvir      68
5     Sara      55
14    Sara      55
```

Without the key level you can't tell which department each row came from. Also notice that **Sara appears twice** in Sales: the duplicate wasn't removed first. That is why §3.7 runs `drop_duplicates` before grouping.

> If the result has the same shape as the input, `groupby(...).transform(...)` (§3.7) is usually cleaner than `apply`.

### 2.6 `observed` — unused categories (only for Categorical keys)

This applies only when a grouping key is `Categorical`. A category can exist even if no row uses it; here, `Marketing` has no employees.

- `True` (default since pandas 3.0): show only the categories that actually appear.
- `False`: show every category, including empty ones.

```python
cat = df.assign(dept=pd.Categorical(df["dept"],
                                    categories=["Finance", "HR", "IT", "Sales", "Marketing"]))

cat.groupby("dept")["salary"].agg(["sum", "mean", "count"]).round(2)        # observed=True
```

```
         sum   mean  count
dept                      
Finance  351  70.20      5
HR       243  40.50      6
IT       544  60.44      9
Sales    408  51.00      8
```

```python
cat.groupby("dept", observed=False)["salary"].agg(["sum", "mean", "count"]).round(2)
```

```
           sum   mean  count
dept                        
Finance    351  70.20      5
HR         243  40.50      6
IT         544  60.44      9
Sales      408  51.00      8
Marketing    0    NaN      0
```

For an empty group, `sum` gives `0`, `count` gives `0`, and `mean` gives `NaN`. Use `observed=False` for reports that must list every category.

### 2.7 `dropna` — what to do with missing keys

- `True` (default): rows whose key is `NaN` are left out of the result.
- `False`: `NaN` becomes its own group.

```python
df.groupby("dept", dropna=False)["salary"].sum()
```

```
dept
Finance    351
HR         243
IT         544
Sales      408
NaN         89
Name: salary, dtype: int64
```

Nila (45) and Shanto (44) form the `NaN` group, 89 in total. The default silently loses them:

```python
(df["salary"].sum(),
 df.groupby("dept")["salary"].sum().sum(),
 df.groupby("dept", dropna=False)["salary"].sum().sum())
```

```
(1635, 1546, 1635)
```

1635 − 1546 = 89 missing, a classic source of "my totals don't add up" bugs.

With transformations, `dropna=True` doesn't drop the row. It fills that row with `NaN` (selected rows shown):

```python
df.assign(dept_avg=df.groupby("dept")["salary"].transform("mean").round(2)).loc[[5, 6, 7, 16, 17]]
```

```
      name   dept    city  salary  bonus  dept_avg
5     Sara  Sales   Dhaka      55      6      51.0
6    Karim  Sales  Sylhet      48      5      51.0
7     Nila    NaN   Dhaka      45      3       NaN
16    Lima     HR  Sylhet      41      4      40.5
17  Shanto    NaN     Ctg      44      3       NaN
```

---

## 3. `DataFrame.transform`

```python
DataFrame.transform(func, axis=0, *args, **kwargs)
```

**What it does:** it applies a function and returns a result with the **same length as the input**, one output value per input value. That's the key difference from `agg`, which shrinks the data (a column becomes one number).

**Returns:** a `DataFrame` of the same length.

**Raises:** `ValueError` if the result's length differs from the input's.

These examples use only the numeric columns. Every result has 30 rows, so only the **first 6 are shown**.

```python
num = df[["salary", "bonus"]]
num.sum()
```

```
salary    1635
bonus      174
dtype: int64
```

```python
num.mean()
```

```
salary    54.5
bonus      5.8
dtype: float64
```

### 3.1 `func` — the function to apply (required)

`func` accepts four forms.

**(a) A function** — a lambda, your own `def`, or a NumPy ufunc

```python
num.transform(lambda x: x * 1000).head(6)       # thousand BDT → BDT
```

```
   salary  bonus
0   50000   5000
1   40000   4000
2   50000   5000
3   65000   8000
4   42000   4000
5   55000   6000
```

```python
num.transform(np.sqrt).round(2).head(6)
```

```
   salary  bonus
0    7.07   2.24
1    6.32   2.00
2    7.07   2.24
3    8.06   2.83
4    6.48   2.00
5    7.42   2.45
```

The function must work either on the whole DataFrame or when passed one column at a time (the way `DataFrame.apply` does).

**(b) A string** naming a pandas or NumPy method

```python
num.transform("cumsum").head(6)                 # running total
```

```
   salary  bonus
0      50      5
1      90      9
2     140     14
3     205     22
4     247     26
5     302     32
```

```python
num.transform("cumsum").tail(3)                 # last row = column total
```

```
    salary  bonus
27    1501    158
28    1572    167
29    1635    174
```

**(c) A list of functions/names** → every function is applied to every column, and the columns become a MultiIndex `(column, function)`

```python
num.transform(["cumsum", lambda x: x - x.mean()]).round(3).head(6)
```

```
  salary           bonus         
  cumsum <lambda> cumsum <lambda>
0     50     -4.5      5     -0.8
1     90    -14.5      9     -1.8
2    140     -4.5     14     -0.8
3    205     10.5     22      2.2
4    247    -12.5     26     -1.8
5    302      0.5     32      0.2
```

(Row 0: salary 50 − 54.5 = −4.5; bonus 5 − 5.8 = −0.8.)

**(d) A dict** → `{column: function}`, a different function per column. Columns not listed in the dict are dropped.

```python
num.transform({"salary": lambda x: x * 1000, "bonus": "cumsum"}).head(6)
```

```
   salary  bonus
0   50000      5
1   40000      9
2   50000     14
3   65000     22
4   42000     26
5   55000     32
```

Dict values can also be lists:

```python
num.transform({"salary": ["cumsum", "sqrt"]}).round(2).head(6)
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
```

If an object is both list-like and dict-like, it is treated as a dict.

### 3.2 `axis` — columns or rows

| Value | `func` receives | Use for |
|---|---|---|
| `0` or `'index'` (default) | each **column** (a Series running down) | per-column operations |
| `1` or `'columns'` | each **row** (a Series running across) | per-row operations |

The same function, "divide by the total", in each direction:

```python
num.transform(lambda s: s / s.sum()).round(4).head(6)          # axis=0: share of column total
```

```
   salary   bonus
0  0.0306  0.0287
1  0.0245  0.0230
2  0.0306  0.0287
3  0.0398  0.0460
4  0.0257  0.0230
5  0.0336  0.0345
```

(Row 0 salary: 50 / 1635 = 0.0306. Row 0 bonus: 5 / 174 = 0.0287.)

```python
num.transform(lambda s: s / s.sum(), axis=1).round(3).head(6)  # axis=1: share of the row total
```

```
   salary  bonus
0   0.909  0.091
1   0.909  0.091
2   0.909  0.091
3   0.890  0.110
4   0.913  0.087
5   0.902  0.098
```

(Row 0: 50 / (50 + 5) = 0.909.) `axis="columns"` gives an identical result (`.equals(...)` returns `True`).

### 3.3 `*args` — extra positional arguments for `func`

Anything after `axis` is passed on to `func` positionally.

```python
def add_pct(x, pct):
    return x * (1 + pct / 100)

num.transform(add_pct, 0, 10).head(6)        # axis=0, then pct=10 → 10% raise
```

```
   salary  bonus
0    55.0    5.5
1    44.0    4.4
2    55.0    5.5
3    71.5    8.8
4    46.2    4.4
5    60.5    6.6
```

**Pitfall:** `axis` comes before `*args`, so the first extra positional value is taken as `axis`:

```python
num.transform(add_pct, 10)
```

```
ValueError: No axis named 10 for object type DataFrame
```

So either pass `axis` explicitly before the args or, better, use `**kwargs`.

### 3.4 `**kwargs` — extra keyword arguments for `func`

```python
def scale(x, factor=1, offset=0):
    return x * factor + offset

num.transform(scale, factor=1000, offset=500).head(6)
```

```
   salary  bonus
0   50500   5500
1   40500   4500
2   50500   5500
3   65500   8500
4   42500   4500
5   55500   6500
```

Mixing both: `axis=0` and `factor=2` positionally, `offset=1` by keyword.

```python
num.transform(scale, 0, 2, offset=1).head(6)
```

```
   salary  bonus
0     101     11
1      81      9
2     101     11
3     131     17
4      85      9
5     111     13
```

### 3.5 When `transform` raises `ValueError`

The output must keep the input's length. Aggregating or filtering breaks that:

```python
num.transform("sum")                    # aggregates to 1 value per column
num.transform(lambda x: x.head(3))      # returns only 3 of 30 rows
```

```
ValueError: Function did not transform
```

For aggregations, use `num.agg("sum")`.

### 3.6 Don't mutate inside `func`

Functions that modify the object they receive (for example `x.iloc[0] = 0`, or an in-place `x += 1`) are not supported. They can produce wrong results or errors. Always **return a new value**.

### 3.7 Bonus: `groupby` + `transform` (the most common real use)

On its own, `DataFrame.transform` works on whole columns. Combined with `groupby`, it computes one value per group and **broadcasts it back to every row of that group**. The result lines up with the original DataFrame, so you can add "group statistic" columns without a merge.

All three functions together on the same dataset:

```python
out = (
    df.drop_duplicates(ignore_index=True)        # 1. remove the 3 exact duplicates → 27 rows
      .assign(
          dept_avg=lambda d: d.groupby("dept")["salary"].transform("mean").round(2),       # 2. dept mean on every row
          diff=lambda d: (d["salary"] - d.groupby("dept")["salary"].transform("mean")).round(2),  # 3. distance from it
      )
)
print(out)
```

```
      name     dept    city  salary  bonus  dept_avg   diff
0     Rafi       IT   Dhaka      50      5     61.75 -11.75
1     Mina       HR     Ctg      40      4     40.50  -0.50
2   Tanvir       IT   Dhaka      65      8     61.75   3.25
3     Mina       HR     Ctg      42      4     40.50   1.50
4     Sara    Sales   Dhaka      55      6     50.83   4.17
5    Karim    Sales  Sylhet      48      5     50.83  -2.83
6     Nila      NaN   Dhaka      45      3       NaN    NaN
7     Arif  Finance     Ctg      70      9     70.20  -0.20
8      Jui       IT  Sylhet      58      6     61.75  -3.75
9   Sabbir       HR   Dhaka      38      3     40.50  -2.50
10   Tania    Sales     Ctg      52      5     50.83   1.17
11   Hasan  Finance   Dhaka      75     10     70.20   4.80
12    Rumi       IT     Ctg      61      7     61.75  -0.75
13  Faisal    Sales  Sylhet      47      4     50.83  -3.83
14    Lima       HR  Sylhet      41      4     40.50   0.50
15  Shanto      NaN     Ctg      44      3       NaN    NaN
16   Nabil       IT   Dhaka      72      9     61.75  10.25
17   Priya  Finance  Sylhet      66      8     70.20  -4.20
18  Tanvir       IT   Dhaka      68      8     61.75   6.25
19    Mitu       HR     Ctg      39      3     40.50  -1.50
20   Rakib    Sales   Dhaka      53      5     50.83   2.17
21    Sumi  Finance     Ctg      69      8     70.20  -1.20
22   Jamal       IT  Sylhet      57      6     61.75  -4.75
23     Jui    Sales     Ctg      50      5     50.83  -0.83
24    Omar       HR   Dhaka      43      4     40.50   2.50
25    Ruma  Finance   Dhaka      71      9     70.20   0.80
26   Zahid       IT     Ctg      63      7     61.75   1.25
```

**Why deduplicate first?** Compare the department means before and after:

| dept | mean on raw `df` | mean after `drop_duplicates()` | reason |
|---|---|---|---|
| Finance | 70.20 | 70.20 | no duplicates |
| HR | 40.50 | 40.50 | Mina's rows differ, so both are kept |
| IT | 60.44 | **61.75** | duplicate Rafi (50) removed: 544 / 9 → 494 / 8 |
| Sales | 51.00 | **50.83** | duplicate Sara (55) and Karim (48) removed: 408 / 8 → 305 / 6 |

Nila and Shanto get `NaN` because of `dropna=True`. Use `groupby("dept", dropna=False)` to give them their own group.

---

## Quick reference

| Function | Parameter | Default | One-line meaning |
|---|---|---|---|
| `drop_duplicates` | `subset` | `None` (all cols) | the columns that define a duplicate |
| | `keep` | `'first'` | which copy survives: `'first'`, `'last'`, `False` (none) |
| | `inplace` | `False` | modify in place; **deprecated in 3.1** |
| | `ignore_index` | `False` | renumber the result 0…n-1 |
| `groupby` | `by` | `None` | label / list / function / dict / Series / `Grouper` |
| | `level` | `None` | group by MultiIndex level(s) |
| | `as_index` | `True` | keys as the index (`True`) or as columns (`False`) |
| | `sort` | `True` | sort the group keys |
| | `group_keys` | `True` | add a key level to `apply` results |
| | `observed` | `True` (since 3.0) | hide unused categorical categories |
| | `dropna` | `True` | drop `NaN` keys (`False` makes `NaN` its own group) |
| `transform` | `func` | required | function / string / list / dict |
| | `axis` | `0` | `0` = per column, `1` = per row |
| | `*args` | — | extra positional args for `func` (they come after `axis`!) |
| | `**kwargs` | — | extra keyword args for `func` |
