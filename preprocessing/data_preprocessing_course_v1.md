# Data Preprocessing for AI/ML — Level 0 → Production

> **Version:** v1 (2026-11-30) · **Format:** self-paced, no timeline · **Cost:** $0 (all tools and data are free)
> **Stack:** Python 3.13+, pandas 3.x, scikit-learn 1.9, Hugging Face `tokenizers`/`datasets`/`transformers`, `uv`, `pytest`
> **Practice data:** `messy_tickets.csv` (comes with this course) + the Bitext customer-support dataset you already downloaded for ticket-tagger

---

## How to use this course

**Every level has the same parts:**

1. **Goal**: what you can do at the end.
2. **Concepts**: short explanations, each with a concrete before → after example.
3. **Code**: minimal snippets. A plain-language line after each one explains what it does.
4. **Practice**: exercises on real files. Most have an **expected number** you can check your result against.
5. **Self-check**: questions with hidden answers (`<details>`). Answer them out loud before you open them.
6. **Ready when**: concrete tests that tell you the level is finished.

**Rules for yourself**

- Type the code yourself. Don't paste it. You learn by writing it.
- Every exercise goes into one repo, `preprocessing-lab/`, with one file per level (`l0_inspect.py`, `l1_pandas.py`, …) and tests in `tests/`.
- When your number doesn't match the expected one, stop and find out why. The difference is the lesson. Some numbers depend on a decision you make (for example, which strings count as "missing"). The exercise says which rule it assumed.
- Each level builds on the previous one. Don't skip ahead.

### Where this fits in your master ladder (read this first)

This course is a **prerequisite booster**, not a replacement for the ladder. Pausing everything until all 8 levels are done would turn into another planning loop. Use it in two tracks:

| Track | Levels | When | Unblocks |
|---|---|---|---|
| **A: now** | L0, L1, L2, L3 | Before you return to S1 Session 3 | `data.py`, `clean_text`, dedup, the split test |
| **B: just-in-time** | L4 | Alongside S1 Sessions 3–4 | `model.py` (TF-IDF) |
| | L5, L6 | With MSc revision 2.1 (Data Preparation) and before S5 | Mixed features, leakage, pipelines |
| | L7 | Before S7 (chunking), S23 (HF tokenizers), S32 (dedup at scale), S35 (chat templates) | Transformer-era preprocessing |
| | L8 | Before S2 (Pydantic), S12 (PII), S20 (performance), S22 (data versioning) | Production habits |
| **Capstone** | — | Closes S1 | Production `data.py` for ticket-tagger |

### Setup (once)

```bash
mkdir preprocessing-lab && cd preprocessing-lab
uv init --package --name prep_lab
uv add pandas pyarrow scikit-learn ftfy beautifulsoup4
uv add --dev pytest ruff hypothesis
mkdir data && mv ~/Downloads/messy_tickets.csv data/
cp ../ticket-tagger/data/bitext.csv data/
```

- `uv init --package` creates the `src/` layout you already know from ticket-tagger.
- `ftfy` fixes broken text encodings. `beautifulsoup4` strips HTML. `hypothesis` is for property-based tests (L8).
- Later levels add `transformers datasets tokenizers` (L7) and `pandera datasketch` (L7–L8).

### The practice dataset: `messy_tickets.csv`

There are 2,925 support tickets in 12 columns. Every column has the kinds of problems real exports have. You'll find most of them yourself in L0.

| Column | Meant to be | What's wrong with it (partial list) |
|---|---|---|
| `ticket_id` | int, unique | duplicate rows; ID collisions |
| `customer_id` | str | fine, but useful for group splits (L6) |
| `created_at` | datetime | 5 formats, timezones, Unix epochs, impossible dates |
| `channel` | category | case, spaces, `unknown`, blanks |
| `region` | category | `NA` means *North America*, not "missing" |
| `priority` | ordered category | `h`, `1`, `urgent`, `med`, … |
| `is_premium` | bool | 13 spellings, including `maybe` |
| `order_amount` | float | `$1,200.50`, `BDT 950`, `12,5`, `N/A`, negatives, `999999` |
| `customer_age` | int | `thirty`, `250`, `-1`, `45.0`, spaces |
| `satisfaction_score` | int 1–5 | `five`, `6`, `4.5`, `NaN` |
| `text` | free text | HTML, URLs, emails, phones, emojis, mojibake, ALL CAPS, Bangla/Banglish, blanks |
| `intent` | label | case and space variants, blanks, conflicting labels on the same text |

---

# Level 0: What data is, and how to look at it

**Goal:** load any common file, describe every column's real type, and list what's wrong with the data *before* changing anything.

## 0.1 The preprocessing mental model

```
raw files ──► load ──► inspect ──► clean ──► validate ──► split ──► features ──► model
                         ▲                                 │
                         └──── fit only on train ◄─────────┘
```

- **Load:** get bytes from disk into a DataFrame without losing information.
- **Inspect:** measure the problems first. Don't fix anything yet.
- **Clean:** fix types, spellings, missing values, duplicates. These are rules that don't learn from the data.
- **Validate:** check that the cleaned data meets your expectations (schema, ranges).
- **Split:** train/validation/test. *After* this point, anything that **learns from data** (scalers, vocabularies, imputers) may only look at train.
- **Features:** turn clean data into numbers the model can use.

**The one rule that matters most:** cleaning rules you write by hand ("strip spaces", "map `Y` → True") are safe before the split. Anything *computed from the data* (a mean, a vocabulary, a category list) must be learned from train only. You'll come back to this in L6.

## 0.2 Python's basic types and their traps

| Type | Example | Trap |
|---|---|---|
| `str` | `"45"` | Looks like a number but isn't. `"45" + "1"` → `"451"` |
| `int` | `45` | `int("45.0")` → **ValueError**. Use `int(float("45.0"))` |
| `float` | `0.1` | `0.1 + 0.2 == 0.3` → **False**. Compare with `math.isclose` |
| `bool` | `True` | `bool("False")` → **True**, because any non-empty string is truthy |
| `None` | `None` | Python's "no value". Not the same as `float("nan")` |
| NaN | `float("nan")` | `nan == nan` → **False**. Test with `math.isnan` / `pd.isna` |

Two more:
- `round(2.5)` → `2` and `round(3.5)` → `4`. Python rounds halves to the nearest even number (banker's rounding).
- Money stored as `float` slowly picks up rounding errors. Store it as integer cents or `decimal.Decimal` when exact values matter.

## 0.3 pandas dtypes (pandas 3.x)

| pandas dtype | Holds | Missing value | Notes |
|---|---|---|---|
| `int64` | integers | **can't hold missing** | One missing value turns the whole column into `float64` |
| `Int64` (capital I) | integers | `pd.NA` | Nullable integer. Use it for "integer with gaps" |
| `float64` | decimals | `NaN` | |
| `bool` | True/False | **can't hold missing** | |
| `boolean` | True/False | `pd.NA` | Nullable boolean |
| `str` | text | `NaN` | **New default in pandas 3.** Older pandas used `object` |
| `category` | a fixed set of labels | `NaN` | Saves memory and can be ordered (`low < medium < high`) |
| `datetime64[us]` / `datetime64[us, UTC]` | timestamps | `NaT` | Can be timezone-naive or timezone-aware |
| `object` | any Python object | anything | A warning sign: usually means mixed types |

**Example: one missing value changes the dtype**

| Input values | Inferred dtype |
|---|---|
| `[18, 25, 40]` | `int64` |
| `[18, None, 40]` | `float64` → `18.0, NaN, 40.0` |
| same, with `dtype="Int64"` | `Int64` → `18, <NA>, 40` |

## 0.4 Loading files

```python
df = pd.read_csv("data/messy_tickets.csv")
```
pandas guesses each column's type and turns some strings into NaN on its own.

```python
raw = pd.read_csv("data/messy_tickets.csv", dtype=str, keep_default_na=False)
```
**The "raw-first" pattern.** Every cell comes in as the exact string from the file, and nothing becomes NaN. You then decide, column by column, what counts as missing and how to parse it. Use this for messy data.

**Why `keep_default_na=False` matters.** By default, `read_csv` treats about 20 strings as missing, including `""`, `"NA"`, `"N/A"`, `"null"`, `"NaN"`, `"None"` and `"nan"`. In `messy_tickets.csv`, `region = "NA"` means *North America*. With the defaults, all 344 North-America rows silently become missing.

Other useful `read_csv` arguments:

| Argument | Use it for |
|---|---|
| `usecols=[...]` | load only the columns you need (faster, less memory) |
| `nrows=1000` | take a quick look at a huge file |
| `encoding="utf-8"` | the default. Use `"utf-8-sig"` to strip a BOM, `"latin-1"` for old Windows exports |
| `sep=";"` | European CSVs often use `;` |
| `na_values=["-", "none"]` | add your own missing markers |
| `chunksize=100_000` | stream a file that doesn't fit in memory (L8) |

**Other formats**

| Format | Read with | When you'll see it |
|---|---|---|
| JSON array | `pd.read_json(path)` | API dumps |
| JSON Lines (one object per line) | `pd.read_json(path, lines=True)` | logs, Hugging Face datasets, LLM fine-tuning data |
| Parquet | `pd.read_parquet(path)` | the production standard: typed, compressed, by columns |
| Excel | `pd.read_excel(path)` (needs `openpyxl`) | business users |

**About BOMs.** `messy_tickets.csv` starts with a UTF-8 BOM (three invisible bytes Excel adds). pandas strips it automatically. Python's built-in `open()` + `csv` module don't, so your first column would be named `"﻿ticket_id"`. If a column "doesn't exist" but you can see it printed, check for a BOM.

## 0.5 The first-look checklist

Run these on every new dataset, in this order:

| Step | Code | Question it answers |
|---|---|---|
| 1 | `df.shape` | How big is it? |
| 2 | `df.head(10)`, `df.sample(10, random_state=0)` | What does a row look like? (`sample` avoids the sorted first rows) |
| 3 | `df.dtypes` / `df.info()` | Did pandas guess the types right? |
| 4 | `df.isna().sum()` | Where are the missing values? |
| 5 | `df.nunique()` | Which columns are IDs, categories, free text? |
| 6 | `df[col].value_counts(dropna=False)` | What spellings exist? (do this for every column with few unique values) |
| 7 | `df.describe()` | Ranges of numeric columns (after you've parsed them) |
| 8 | `df.duplicated().sum()` | Are there whole-row duplicates? |

**Write down what you find, don't fix it yet.** For each column, record: the intended type, the problems you saw, and a fix you'd propose. This becomes your *data report*, and your cleaning code will implement it.

## Practice L0

**Ex 0.1. Load two ways.** Load `messy_tickets.csv` with default `read_csv` and with the raw-first pattern. Compare `df.isna().sum()` for both.
Expected: shape `(2925, 12)`. With defaults, `region` has **1,061** NaN. In the raw version: `"NA"` = 344, `"N/A"` = 370, `""` = 347. Explain in one sentence why "1,061 missing" is wrong.

**Ex 0.2. Count the spellings.** With the raw version, count distinct values of `channel` and `is_premium`.
Expected: **11** and **13**. List them.

**Ex 0.3. Missing text.** How many `text` values are missing?
Expected: default load says **26**. In the raw version, `== ""` finds **8**, and `.str.strip() == ""` finds **28**. Explain the three numbers (hint: `"N/A"` and `"   "`).

**Ex 0.4. Type trap drill.** In a Python shell, predict and then run: `bool("False")`, `int("45.0")`, `0.1 + 0.2 == 0.3`, `float("nan") == float("nan")`, `round(2.5)`.

**Ex 0.5. Data report.** Write `reports/messy_tickets_report.md` with one table row per column: intended type · problems found · proposed fix. Aim for at least 3 problems in `created_at`, `order_amount` and `text`. You'll check it against what you discover in L2–L3.

**Ex 0.6. Other formats.** Save the raw DataFrame to JSON Lines and to Parquet. Reload both, and compare file sizes and dtypes.

## Self-check L0

<details><summary>1. Why does an integer column with one missing value become float64?</summary>
NumPy's `int64` has no bit pattern for "missing". NaN is a float value, so pandas upcasts the whole column to float. Nullable `Int64` keeps the integers and uses `pd.NA`.
</details>

<details><summary>2. When should you use dtype=str + keep_default_na=False?</summary>
When the data is messy or comes from humans or exports: you want to see every original string and decide yourself what "missing" means. Clean, typed sources (Parquet, a database) don't need it.
</details>

<details><summary>3. Why is df.head() alone a bad first look?</summary>
Files are often sorted (by date, ID or source), so the first rows aren't typical. `sample(random_state=…)` gives a reproducible random view.
</details>

<details><summary>4. What's the difference between None, NaN, pd.NA and NaT?</summary>
`None` is Python's no-value object. `NaN` is a float that means "not a number" (used for float and default `str` columns). `pd.NA` is pandas' missing marker for nullable dtypes (`Int64`, `boolean`). `NaT` is "not a time" for datetimes. `pd.isna()` detects all of them.
</details>

**Ready when:** given an unfamiliar CSV, within 15 minutes you can produce a column-by-column data report with the intended type and the problems, without changing the data.

---

# Level 1: pandas fluency

**Goal:** select, filter, transform, group and join data with vectorized pandas, with no Python loops and no surprises about copies.

## 1.1 Selecting

| You want | Code | Returns |
|---|---|---|
| one column | `df["text"]` | Series |
| several columns | `df[["text", "intent"]]` | DataFrame (note the double brackets) |
| rows by condition | `df[mask]` | DataFrame |
| rows + columns by label | `df.loc[mask, ["text"]]` | DataFrame |
| by position | `df.iloc[0:5, 0:2]` | DataFrame |

**Use `.loc` for assignment.** `df.loc[mask, "col"] = value` is the one correct way to update some rows of a column.

## 1.2 Boolean masks (where your earlier `and` bug came from)

A mask is a Series of True/False, one value per row.

| Operator | Meaning | Example |
|---|---|---|
| `&` | and, row by row | `(df.a > 1) & (df.b == "x")` |
| `\|` | or | `(df.channel == "email") \| (df.channel == "web")` |
| `~` | not | `~df.text.str.contains("refund")` |
| `.isin([...])` | is one of | `df.channel.isin(["email", "web"])` |
| `.between(a, b)` | a ≤ x ≤ b | `df.age.between(13, 100)` |
| `.isna()` / `.notna()` | missing / not missing | `df.age.notna()` |

- **Always put parentheses around each condition.** `&` binds more tightly than `==`.
- **Never use `and`/`or`/`not` on Series.** They need one True/False and raise `ValueError: The truth value of a Series is ambiguous`.
- **Never compare with `== np.nan`.** It is always False. Use `.isna()`.

## 1.3 Creating and changing columns

**Vectorized vs `apply`**

| Approach | Example | Speed |
|---|---|---|
| vectorized | `df["len"] = df["text"].str.len()` | fast (C loop) |
| `.map(dict)` | `df["ch"].map({"e": "email"})` | fast |
| `.apply(func)` | `df["text"].apply(my_func)` | slow (Python loop, one call per row) |

Use `apply` only when no vectorized method exists, and write it as a named, tested function.

**The `.str` accessor**, string methods for a whole column:

| Method | Before → After |
|---|---|
| `.str.strip()` | `"  Email "` → `"Email"` |
| `.str.lower()` | `"Email"` → `"email"` |
| `.str.replace(r"\s+", " ", regex=True)` | `"a   b"` → `"a b"` |
| `.str.contains("refund", case=False)` | → True/False mask |
| `.str.fullmatch(r"\d+")` | `"123"` → True, `"12a"` → False |
| `.str.extract(r"#(\d+)")` | `"order #123"` → `"123"` |
| `.str.len()` | `"abc"` → `3` |
| `.str.split().str.join(" ")` | collapses all whitespace runs into one space |

**Method chaining** keeps a cleaning step readable:

```python
clean = (
    raw
    .assign(channel=lambda d: d["channel"].str.strip().str.lower())
    .query("channel != ''")
    .reset_index(drop=True)
)
```
Each line is one step. `assign` makes a new column (or replaces one), and `lambda d` means "the DataFrame at this point in the chain".

## 1.4 Copy-on-Write (pandas 3 behavior)

In pandas 3, every selection behaves like a **new copy**. Changing it never changes the original.

| Code | pandas 3 result |
|---|---|
| `sub = df[df.a > 1]; sub["b"] = 0` | changes `sub` only. `df` is untouched. No warning |
| `df["b"][df.a > 1] = 0` (chained assignment) | **does nothing to `df`** (pandas warns) |
| `df.loc[df.a > 1, "b"] = 0` | correct: changes `df` |

The `SettingWithCopyWarning` from older pandas tutorials no longer exists in pandas 3. If a tutorial "fixes" it with `.copy()`, that's only needed for old versions.

## 1.5 groupby: `agg` vs `transform`

| | `agg` | `transform` |
|---|---|---|
| Output length | one row per **group** | one row per **original row** |
| Index | the group keys | the original index |
| Use for | summary tables | adding a per-group value to every row; filtering |

**Example.** Tickets per customer:

| customer_id | ticket_id |
|---|---|
| C1 | 1 |
| C1 | 2 |
| C2 | 3 |

- `df.groupby("customer_id")["ticket_id"].agg("count")` → `C1: 2, C2: 1` (2 rows)
- `df.groupby("customer_id")["ticket_id"].transform("count")` → `2, 2, 1` (3 rows, lined up with `df`)

Common aggregations: `count`, `size` (counts NaN too), `nunique`, `mean`, `median`, `min`, `max`, `first`, and `lambda x: x.value_counts().index[0]` (the most common value).

## 1.6 Joining tables

```python
merged = tickets.merge(customers, on="customer_id", how="left", validate="many_to_one", indicator=True)
```
- `how="left"` keeps every ticket even if the customer is missing.
- `validate="many_to_one"` **raises an error** if `customers` has duplicate `customer_id` values. Without it, a duplicate key silently multiplies your rows.
- `indicator=True` adds a `_merge` column (`both`, `left_only`), so you can count tickets with no customer.

| `how` | Keeps |
|---|---|
| `inner` | only keys in both |
| `left` | all left rows |
| `outer` | everything |

`pd.concat([df1, df2])` stacks rows. Check `ignore_index=True`, and make sure the columns match.

## 1.7 Reshaping (know they exist)

- `pivot_table(index="channel", columns="priority", values="ticket_id", aggfunc="count")`: long → wide summary.
- `melt(...)`: wide → long. Useful when each metric is in its own column.

## Practice L1

Use the **raw** load from L0 for all of these.

**Ex 1.1. Normalize and count.** Make `channel_n = channel.str.strip().str.lower()` and count its values.
Expected: email **835**, phone **549**, chat **542**, web **496**, `""` **284**, unknown **219**.

**Ex 1.2. Masks.** Count rows where `channel_n` is email or web **and** `text` contains "refund" (case-insensitive). Write it once with `|` and once with `.isin`. The counts must match.

**Ex 1.3. agg vs transform.** Count customers, find the largest number of tickets for one customer, and count the rows that belong to customers with ≥10 tickets.
Expected: **400** customers, max **16** tickets, **901** rows. Use `transform` for the last one.

**Ex 1.4. Majority value per group.** For each `customer_id`, find their most common `channel_n` and add it as a column on every row (`transform` + `value_counts().index[0]`).

**Ex 1.5. Safe merge.** Build a tiny `customers` table (`customer_id`, `segment`) with **one duplicate key** on purpose. Merge it with `validate="many_to_one"` and watch it fail. Fix the table, merge with `indicator=True`, and count `left_only` rows.

**Ex 1.6. Copy-on-Write.** Show in a test that chained assignment doesn't change `df`, and that `.loc` does.

**Ex 1.7. Vectorized vs apply.** Time `df.text.str.len()` against `df.text.apply(len)` with `%timeit` or `time.perf_counter`, on Bitext (26k rows). Write down the ratio.

## Self-check L1

<details><summary>1. Why must each condition in a mask have parentheses?</summary>
Python evaluates `&` before `==`/`>`. `df.a > 1 & df.b == 2` is parsed as `df.a > (1 & df.b) == 2`, which is wrong or an error.
</details>

<details><summary>2. When would you use transform instead of agg?</summary>
When you need the group result back on every original row: to filter rows by a group property (customers with ≥10 tickets, texts with >1 label) or to add a per-group feature (the customer's average order amount).
</details>

<details><summary>3. What does validate= protect you from in merge?</summary>
Unexpected duplicate keys. A duplicate key on the "one" side multiplies rows silently: 1,000 tickets can become 1,040 without an error.
</details>

<details><summary>4. In pandas 3, why does df["b"][mask] = 0 not change df?</summary>
Under Copy-on-Write, `df["b"]` gives you a new object. Assigning into it changes only that temporary object, never `df`. Use `df.loc[mask, "b"] = 0`.
</details>

**Ready when:** you can write any filter, group-summary or join on `messy_tickets.csv` without loops and without looking up `&` vs `and`, and explain `agg` vs `transform` with an example.

---
# Level 2: Cleaning and type coercion

**Goal:** turn every raw column into its correct type, with an explicit rule for every messy value and a count of what each rule changed.

## 2.1 The cleaning contract

For every column, your code should make four decisions explicit:

1. **Valid values:** what a correct value looks like.
2. **Mapping:** how each known variant becomes the valid form.
3. **Missing:** which raw strings mean "missing".
4. **Invalid:** what happens to anything else (→ missing, → quarantine, or → error).

Then **count** each outcome. A cleaning step that doesn't report its counts can't be checked.

## 2.2 Categories (strings with a fixed set of values)

**Steps:** strip → lowercase → map known variants → everything else becomes missing.

| raw `channel` | after strip + lower | after mapping |
|---|---|---|
| `" EMAIL"` | `email` | `email` |
| `"Chat "` | `chat` | `chat` |
| `"unknown"` | `unknown` | `<NA>` |
| `""` | `""` | `<NA>` |

```python
CHANNELS = {"email": "email", "chat": "chat", "phone": "phone", "web": "web"}
channel = raw["channel"].str.strip().str.lower().map(CHANNELS)
```
`.map(dict)` replaces each value with its dictionary value, and **anything not in the dictionary becomes NaN**. That's what you want here: unknown spellings never sneak through.

- Is `"unknown"` missing or a real category? It's a *decision*. For a model, "the customer chose not to say" can be useful information. Write down the decision.
- **Ordered categories** (priority): use `pd.CategoricalDtype(["low", "medium", "high"], ordered=True)`, so that `low < high` comparisons and sorting work.
- **Ambiguous codes** like `priority = "1"`: is 1 high or low? **Don't guess.** Map it to missing and write it down as a question for the data owner. Guessing labels is how silent bugs start.

## 2.3 Booleans

```python
YES_NO = {"yes": True, "y": True, "true": True, "1": True,
          "no": False, "n": False, "false": False, "0": False}
is_premium = raw["is_premium"].str.strip().str.lower().map(YES_NO).astype("boolean")
```
Normalize, map both sides explicitly, and use nullable `boolean` so that `"maybe"` and `""` become `<NA>`, not False.

**The trap:** `raw["is_premium"].astype(bool)` turns every non-empty string into True, including `"no"`, `"False"` and `"0"`.

## 2.4 Numbers

**Problem → rule**

| raw | problem | rule |
|---|---|---|
| `"$1,200.50"` | currency symbol, thousands separator | remove `$`, remove `,` |
| `"BDT 950"` | currency code | remove the prefix |
| `"12,5"` | decimal comma (European) | if the pattern is `digits,1–2 digits`, then `,` → `.` |
| `"N/A"`, `"-"`, `"none"` | missing markers | → NaN |
| `"-50"` | negative | parses fine. Is it valid? That's a **domain** question (refund? error?) |
| `"999999"` | sentinel ("unknown" stored as a number) | parses fine, then flag it |
| `"thirty"` | not numeric | → NaN via `errors="coerce"`, and count it |

```python
num = pd.to_numeric(cleaned_strings, errors="coerce")
```
`errors="coerce"` turns anything unparseable into NaN instead of raising. **Always count how many values became NaN** (`num.isna().sum() - originally_missing`). Otherwise `coerce` hides bugs.

- **Order matters.** Check for the decimal comma *before* removing thousands separators. Otherwise `"12,5"` becomes `125`.
- **Currency mixing:** `$` and `BDT` amounts can't be compared without conversion. The honest fix is to add a `currency` column and convert, or to keep one currency and mark the rest as missing. Never just strip the symbol and mix them.
- **Integers with gaps:** `pd.to_numeric(...).astype("Int64")`. A value like `"45.0"` parses to `45.0`, and `Int64` accepts it because it has no fractional part. `4.5` would raise, which is good: it tells you the column isn't really integer.

## 2.5 Dates and times

**Dates are the most common source of silent bugs.** `03/04/2026` is 3 April in Bangladesh and the UK, and 4 March in the US.

**The production rule:** one explicit format per pattern. Never let pandas guess with mixed formats.

| Pattern in `messy_tickets.csv` | Format | Timezone |
|---|---|---|
| `2026-03-05 14:22:00` | `%Y-%m-%d %H:%M:%S` | none given → you must decide (assume `Asia/Dhaka`?) |
| `2026-03-05T14:22:00+06:00` | `ISO8601` | in the string |
| `05/03/2026` | `%d/%m/%Y` | none given |
| `Mar 5, 2026` | `%b %d, %Y` | none given |
| `1772690520` | Unix epoch seconds (`unit="s"`) | UTC by definition |

```python
m = s.str.fullmatch(r"\d{2}/\d{2}/\d{4}")
parsed = pd.to_datetime(s[m], format="%d/%m/%Y", errors="coerce")
```
Pick out the rows matching one pattern, then parse only those with an exact format. Do this once per pattern and combine the results into one column.

```python
parsed.dt.tz_localize("Asia/Dhaka").dt.tz_convert("UTC")
```
`tz_localize` says "these naive times *are* Dhaka time". `tz_convert` moves them to UTC. **Store UTC, display local.**

- Mixing naive and timezone-aware values in one `to_datetime` call raises `Mixed timezones detected`. That error is pandas protecting you. Don't silence it with `utc=True` on naive times unless you really know they are UTC.
- `errors="coerce"` turns impossible dates (`2026-02-30`, `13/13/2026`) into `NaT`. Count them.
- Sanity-check the result: `min()` and `max()` must fall inside the period the data covers.

## 2.6 Missing values

**Why is it missing?** The reason decides the fix.

| Type | Meaning | Example | Consequence |
|---|---|---|---|
| MCAR (missing completely at random) | unrelated to anything | a random export glitch | dropping rows is unbiased (but loses data) |
| MAR (missing at random) | depends on *other observed* columns | phone-channel tickets never record age | impute using those columns |
| MNAR (missing not at random) | depends on the *missing value itself* | big spenders hide their order amount | the fact that it's missing is information. Add an indicator |

**Options**

| Option | When | Risk |
|---|---|---|
| Drop rows | few rows missing, MCAR | bias if not MCAR; loses data |
| Drop column | mostly missing *and* not useful | loses information |
| Impute a constant (`"unknown"`, 0) | categories; "absence" has a meaning | 0 can be a real value |
| Impute median/mode | numeric/categorical, MAR | shrinks variance; **must be fitted on train only** (L6) |
| Missing indicator column | MNAR or unsure | adds a column |
| Leave NaN | the model handles it (tree boosters like LightGBM/XGBoost) | — |

**For a text classifier:** rows with no text or no label can't be used for training. Drop them and report the count. **At inference** you can't drop a request. Return "unknown" or route it to a human. Decide this now; it becomes an API behavior in S2.

## 2.7 Duplicates (four kinds)

| Kind | Example | Fix |
|---|---|---|
| Exact row duplicate | the same ticket exported twice | `drop_duplicates()` |
| Key duplicate, different content | two different tickets share `ticket_id` (ID collision) | **don't drop silently**: quarantine and report |
| Normalized duplicate | `"Cancel  my order"` vs `"cancel my order"` | dedup on a *normalized key* column |
| Conflicting labels | same text, different `intent` | majority vote, drop all, or send for relabeling |

**Conflicting labels: the trade-off in numbers** (from this dataset; you'll reproduce it in Ex 2.8):
after exact dedup and normalization, **22** distinct texts carry more than one label, and those texts cover **669** rows. "Drop every row whose text has >1 label" throws all 669 away. "Keep the majority label" drops only the **38** minority rows. Usually the right policy: **if the majority label holds ≥ 80% of the copies, keep the majority; otherwise drop all copies.** The 80% is a threshold you choose and write down.

This is why the simple rule from ticket-tagger (`n_labels == 1`) is fine for Bitext but too aggressive for messy real-world data.

## 2.8 Outliers and invalid values

**Use domain rules before statistics.** Age 250 isn't an "outlier". It's *impossible*. Statistics are for values that are *possible but unusual*.

| Check | Rule | Example result |
|---|---|---|
| Domain range | `age.between(13, 100)` | `250`, `-1`, `0` → invalid |
| Sentinel | `amount == 999999` | "unknown" stored as a number |
| IQR rule | outside `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]` | flags unusually large orders |
| z-score | `abs((x − mean) / std) > 3` | assumes a roughly normal shape. **Bad for skewed money data** |

**What to do with an outlier:** remove (only if invalid), **clip** (cap it at a percentile), **flag** (add a column), or **transform** (`log1p` for skewed money). For valid-but-extreme values, prefer flag/transform over deleting them.

**Order matters for IQR:** compute the fences *after* removing sentinels and impossible values. `999999` inflates Q3 less than it inflates the mean, but it still distorts the result.

## 2.9 The quarantine pattern

Don't throw bad rows away silently. Split them off with a reason:

| ticket_id | reason |
|---|---|
| 101234 | duplicate ticket_id with different content |
| 102001 | empty text |
| 100877 | missing intent |

Save the quarantined rows (`quarantine.csv`) and report the count for each reason. In production, a sudden jump in one reason is often the first sign that an upstream system has changed.

## Practice L2

Put each column's cleaning in its own function in `src/prep_lab/clean.py`, each with a test.

**Ex 2.1. Channel.** Map to `{email, chat, phone, web}`; everything else becomes missing.
Expected: **503** missing after mapping (284 blank + 219 `unknown`).

**Ex 2.2. Intent labels.** strip → lower → spaces to `_` → `""` to missing.
Expected: exactly **8** distinct labels, **33** missing.

**Ex 2.3. Booleans.** Map `is_premium` as in 2.3.
Expected: True **1,364**, False **1,128**, `<NA>` **433**. Then show the trap: `astype(bool)` gives **2,708** True.

**Ex 2.4. Money.** Write `parse_amount` with the rules in 2.4 (missing markers: `"", n/a, null, -, none`; strip `$` and `BDT`; decimal comma; thousands comma).
Expected: naive `pd.to_numeric` gives **1,115** NaN. Your parser gives **184** NaN, **87** negatives and **60** values equal to 999999. Write tests for each of the 7 problems in the table.

**Ex 2.5. Age.** strip → `to_numeric(errors="coerce")` → valid range 13–100 → `Int64`.
Expected: **294** unparseable or missing, **206** out of range, **2,425** valid, median **44**.

**Ex 2.6. Dates.** Parse `created_at` with one regex + format per pattern (2.5). Naive times are assumed to be `Asia/Dhaka`. Store as UTC.
Expected matches: iso_naive **1,508** (56 impossible dates → NaT), iso_offset **294**, day_first **470** (34 → NaT), month_name **230**, epoch **196**. Total NaT **317**, of which **179** were blank. Final dtype `datetime64[us, UTC]`.

**Ex 2.7. Exact duplicates and ID collisions.** Drop exact duplicate rows, then find duplicate `ticket_id`s.
Expected: **90** exact duplicates → **2,835** rows. Then **20** rows (10 IDs) still share a `ticket_id` with different content. Quarantine them.

**Ex 2.8. Conflicting labels.** After exact dedup, normalize text (strip, lower, collapse spaces) and intent, and drop blank values. Find texts with >1 label.
Expected: **22** texts covering **669** rows. Majority vote drops **38**. Implement the ≥80% rule and report how many rows each policy drops.

**Ex 2.9. Outliers.** On the parsed amounts, compute the IQR fences.
Expected, before removing sentinels and negatives: fences **−173.47 / 401.86**, with **257** rows outside. Then remove 999999 and negatives, recompute, and explain how and why the numbers change.

**Ex 2.10. Cleaning report.** Write one function that runs all the cleaners and returns `(clean_df, quarantine_df, report_dict)`, where `report_dict` holds a count for each rule. Compare it with your L0 data report: what did you miss in L0?

## Self-check L2

<details><summary>1. Why is errors="coerce" dangerous on its own?</summary>
It turns every unparseable value into NaN silently. A format change upstream (for example, a new currency symbol) would become "more missing values" instead of an error. Always count the values it coerced and alert or fail above a threshold.
</details>

<details><summary>2. Why not just use pd.to_datetime(..., format="mixed")?</summary>
It guesses per value. `05/03/2026` could be read as May 3 or March 5 depending on the guess, and you won't know. Explicit formats per pattern are reproducible and fail loudly.
</details>

<details><summary>3. Your age column is 15% missing, mostly from phone tickets. Which missingness type is it, and what follows?</summary>
MAR: it depends on the observed `channel`. Dropping those rows would under-represent phone tickets. Impute (fitted on train) and add a missing indicator, or let a tree model handle the NaN.
</details>

<details><summary>4. Why quarantine ID collisions instead of keeping the first copy?</summary>
"First" is arbitrary (it depends on file order), and both rows may be real tickets with a broken ID. Dropping one silently loses data and hides an upstream bug that someone needs to fix.
</details>

**Ready when:** every column of `messy_tickets.csv` has a typed, tested cleaner. Your counts match the expected numbers (or you can explain why not), and you can defend each decision ("why is `unknown` missing?") in an interview.

---

# Level 3: Text cleaning

**Goal:** clean free text correctly for the model you'll use, handling encodings, Unicode, HTML, personal data and noise, without deleting the signal.

## 3.1 Bytes, encodings and Unicode

- A file holds **bytes**. Python `str` holds **Unicode code points**. **Encoding** (UTF-8, Latin-1, …) is the rule that maps one to the other.
- **Mojibake** is text decoded with the wrong encoding. `café` written as UTF-8 and read as Latin-1 becomes `cafÃ©`. The tell-tale signs are `Ã`, `â€™`, `Â`.

| Broken | Fixed | How |
|---|---|---|
| `cafÃ©` | `café` | `s.encode("latin-1").decode("utf-8")` (only if you know that's what happened) |
| `donâ€™t` | `don't` | `ftfy.fix_text(s)` detects and reverses common cases |

```python
import ftfy
fixed = raw["text"].map(ftfy.fix_text)
```
`ftfy` guesses the wrong-encoding chain and undoes it. Run it **first**, before anything that looks at characters.

## 3.2 Unicode normalization

The same visible text can be stored as different code points.

| Form | What it does | Example |
|---|---|---|
| NFC | combines characters (`e` + ´ → `é`) | safe default for storage |
| NFKC | NFC + "compatibility" folding | `ﬁle` → `file`, `①` → `1`, full-width `Ｈｅｌｌｏ` → `Hello` |

```python
import unicodedata
unicodedata.normalize("NFKC", "ﬁle ① Ｈｅｌｌｏ")   # 'file 1 Hello'
```
- **NFKC for classic features** (TF-IDF): it merges look-alike variants.
- **Careful with NFKC elsewhere:** it changes meaning in some scripts and symbols (superscripts, for example). For transformer inputs, NFC (or nothing) is safer, because the tokenizer has its own normalization.
- **`casefold()` vs `lower()`:** `"Straße".lower()` → `straße`, `"Straße".casefold()` → `strasse`. `casefold` is the correct one for case-insensitive *matching*.
- **Invisible characters** to remove or replace: zero-width space `​`, BOM `﻿`, non-breaking space ` ` (→ normal space).

## 3.3 Regular expressions (the parts you'll actually use)

| Pattern | Matches | Example |
|---|---|---|
| `\s+` | one or more whitespace characters | collapse spacing |
| `\d` / `\d{4}` | a digit / exactly 4 digits | years |
| `\w` | letter, digit or `_` (Unicode-aware in Python 3) | words |
| `[^a-z]` | any character *except* a–z | strip symbols |
| `^` / `$` | start / end of the string | `fullmatch` = `^…$` |
| `(…)` | capture group | `#(\d+)` pulls out the order number |
| `.*?` | as few characters as possible (lazy) | `<.*?>` stops at the first `>` |
| `\b` | word boundary | `\border\b` doesn't match `ordered` |

- **Always use raw strings:** `r"\d+"`. Without the `r`, Python reads `\b` as a backspace.
- **Greedy vs lazy:** on `<p>hi</p>`, `<.*>` matches the whole string; `<.*?>` matches `<p>`.
- **Compile** patterns that you reuse inside functions: `PHONE = re.compile(r"…")`.
- In pandas: `.str.replace(pattern, repl, regex=True)`, `.str.contains(pattern, regex=True)`, `.str.extract(pattern)`.

## 3.4 HTML and markup

| Raw | Clean |
|---|---|
| `<p>cancel my order</p><br>` | `cancel my order` |
| `refund &amp; return` | `refund & return` |

- Simple tags: regex `<[^>]+>` → `" "` (a space, so words don't stick together).
- Real HTML (nested tags, scripts, entities): `BeautifulSoup(s, "html.parser").get_text(" ")`, then `html.unescape` for any entities left.

## 3.5 Masking instead of deleting

URLs, emails, phone numbers and order IDs are **noise for the words but a signal for the intent**. "my email is x@y.com" hints at an account intent. Replace them with **placeholder tokens** instead of deleting them:

| Raw | Masked |
|---|---|
| `track #48213 see https://shop.example.com/o?id=9` | `track <ORDER_ID> see <URL>` |
| `my email is user12@example.com` | `my email is <EMAIL>` |
| `call me +880 1712345678` | `call me <PHONE>` |

This gives you two benefits:
1. **Better features:** 10,000 different order numbers become one token.
2. **Privacy:** personal data doesn't go into your features, logs or training sets. In S12 you'll use Presidio to do this properly. A regex is the first layer.

**Order of operations matters:** mask URLs *before* emails (URLs can contain `@`), and mask emails and URLs *before* phone numbers (both can contain digit runs).

## 3.6 Emojis, numbers, punctuation, case

**Each one is a decision, not a default.**

| Element | Keep when | Remove/normalize when |
|---|---|---|
| Emojis `😡🙏` | sentiment/urgency matters | topic-only classification. Or convert them to words (`:angry_face:`) |
| Numbers | amounts/quantities matter | IDs → mask them |
| Punctuation `!!!` `??` | urgency/tone | bag-of-words topic models |
| Case | `HELP NOW` = urgency; acronyms | classic features (lowercase) |
| Stopwords | **"not", "no", "never"** carry meaning | rarely worth removing for modern models |

## 3.7 Bangla and Banglish (relevant to you)

- Bangla script lives in the Unicode block **U+0980–U+09FF**. Detect it with `[ঀ-৿]`.
- **Script ≠ language.** `amar order kothay` is Bangla written in Latin letters (Banglish). A regex can't detect it. You'd need a language-ID model (S32) or a word list.
- Bangla has no letter case: `.lower()` is harmless but does nothing.
- Normalize with NFC. Bangla vowel signs can be composed in more than one way.
- Don't strip "non-ASCII" characters as cleaning. It deletes Bangla entirely. (A classic bug in English-only tutorials.)

## 3.8 How much to clean depends on the model

| Step | TF-IDF / classic ML | Transformers (BERT, LLMs) |
|---|---|---|
| Fix mojibake | ✅ | ✅ |
| Strip HTML | ✅ | ✅ |
| Mask PII / IDs | ✅ | ✅ |
| Collapse whitespace | ✅ | ✅ |
| Lowercase | ✅ | ❌ for cased models (tokenizer handles case) |
| NFKC | ✅ | ⚠️ usually leave it to the tokenizer |
| Remove punctuation/stopwords | sometimes | ❌ (models use them) |
| Stemming/lemmatizing | sometimes | ❌ |

**Rule:** the more powerful the model, the less you clean. But mojibake, HTML and PII get fixed for every model.

## 3.9 Testing text cleaners

A text cleaner needs a **table of cases**: one row per rule, plus edge cases. In pytest, use `@pytest.mark.parametrize`:

| Input | Expected |
|---|---|
| `"  Cancel   ORDER  "` | `"cancel order"` |
| `"<p>hi</p>"` | `"hi"` |
| `"cafÃ©"` | `"café"` |
| `"x@y.com"` | `"<EMAIL>"` |
| `""` | `""` (must not crash) |
| `"আমার অর্ডার"` | unchanged except whitespace |

Also test **idempotency**: `clean(clean(x)) == clean(x)`. Running the cleaner twice must not change anything more. Masks are the usual way this breaks (a `<URL>` token being matched as HTML).

## Practice L3

**Ex 3.1. Measure the noise** in raw `text` (count rows that contain each pattern):
HTML `<[^>]+>` → **186** · URL `https?://\S+` → **148** · email `[\w.+-]+@[\w-]+\.[\w.]+` → **123** · phone `\+?880\s?1\d{9}` → **109** · mojibake `Ã` → **77** · Bangla script → **42** · emoji range `[\U0001F300-\U0001FAFF]` → **97** · all caps (`str.isupper()`) → **314**.
Then look at 3 examples of each.

**Ex 3.2. Fix encodings.** Apply `ftfy.fix_text` and count the rows that still contain `Ã` (target: 0).

**Ex 3.3. `clean_text_v2`.** Write it in this order: ftfy → NFKC → strip HTML → mask URL → mask email → mask phone → mask `#digits` as `<ORDER_ID>` → lowercase (but not the placeholder tokens) → collapse whitespace. Write a parametrized test with ≥12 cases, including Bangla, empty input and idempotency.

**Ex 3.4. Two variants.** Write `clean_for_tfidf` (everything above) and `clean_for_transformer` (no lowercasing, no NFKC). Show three inputs where the outputs differ.

**Ex 3.5. Regex drill.** Without searching, write patterns for: Bangladeshi mobile numbers (`01XXXXXXXXX`, with or without `+880`), order IDs `#12345`, prices (`$12.50`, `BDT 1,200`), dates `dd/mm/yyyy`. Test each against 3 matching and 3 non-matching strings.

**Ex 3.6. Bring it back to ticket-tagger.** Replace `clean_text` in ticket-tagger with your v2. Did Bitext accuracy change? Bitext has placeholders like `{{Order Number}}`. Decide how your masks interact with them.

## Self-check L3

<details><summary>1. Why mask emails/URLs instead of deleting them?</summary>
Their presence carries signal ("my email is…" suggests an account intent), one placeholder token generalizes better than thousands of unique strings, and masking keeps personal data out of features and logs.
</details>

<details><summary>2. Why shouldn't you lowercase text for bert-base-cased?</summary>
The model's vocabulary and pre-training include case. Lowercasing creates inputs it never saw ("apple" vs "Apple" the company) and throws away signal the tokenizer would have used.
</details>

<details><summary>3. Why must ftfy run before everything else?</summary>
Every later step matches characters. On mojibake (`Ã©`), regexes, NFKC and lowercasing work on the wrong characters, and some steps change the bytes so that the encoding can no longer be reversed.
</details>

<details><summary>4. Why is removing non-ASCII characters a bad cleaning step?</summary>
It deletes every non-English script (all Bangla text) and accented letters. It's a shortcut from English-only tutorials, not a real cleaning rule.
</details>

**Ready when:** your `clean_text_v2` passes ≥12 parametrized tests including idempotency, and you can explain why each step is included, and which steps you'd drop for a transformer.

---
# Level 4: Text → features (classic NLP)

**Goal:** turn cleaned text into a numeric matrix, knowing exactly what each vectorizer setting does to your features.

## 4.1 Tokenization (classic)

| Method | `"I can't track order #123!"` → |
|---|---|
| `str.split()` | `["I", "can't", "track", "order", "#123!"]` |
| regex `\w+` | `["I", "can", "t", "track", "order", "123"]` |
| scikit-learn default `(?u)\b\w\w+\b` | `["can", "track", "order", "123"]` |

**scikit-learn trap:** the default `token_pattern` keeps only tokens of **2+ characters**. `"I need a refund 4 order 5"` → `need, order, refund`. "I", "a", "4" and "5" disappear. For intent detection that's usually fine. For "size 9" or "rate 5 stars" it isn't. Change it with `token_pattern=r"(?u)\b\w+\b"`.

## 4.2 Stopwords, stemming, lemmatization

| Technique | Example | Use it? |
|---|---|---|
| Stopword removal | `"I do not want this"` → `want` | ⚠️ Default lists remove **not**, which flips the meaning. Rarely worth it with TF-IDF (IDF already down-weights common words) |
| Stemming (Porter) | `ordering, ordered` → `order`; `studies` → `studi` | crude and fast. Can help small data |
| Lemmatization (spaCy) | `better` → `good`, `was` → `be` | uses grammar, slower. Free with spaCy |

Measure these instead of assuming they help: run with and without, compare macro-F1 (the metric you build in S1 Session 4).

## 4.3 Bag of words → TF-IDF

**CountVectorizer** counts each word in each document. Word order is lost.

**TF-IDF** (scikit-learn defaults: `smooth_idf=True`, `norm="l2"`):

- idf(t) = ln((1 + n) / (1 + df(t))) + 1, where n = number of documents and df(t) = number of documents containing t
- tfidf(t, d) = count(t, d) × idf(t), then each document's vector is scaled to length 1 (L2 norm)

**Worked example** (check it with scikit-learn in Ex 4.1). Corpus: `cancel my order` · `track my order` · `refund my money`; n = 3.

| term | df | idf = ln(4/(1+df)) + 1 |
|---|---|---|
| cancel, track, refund, money | 1 | ln 2 + 1 = **1.6931** |
| order | 2 | ln(4/3) + 1 = **1.2877** |
| my | 3 | ln 1 + 1 = **1.0000** |

Document 1 before normalization: cancel 1.6931, my 1.0, order 1.2877.
L2 norm = √(1.6931² + 1² + 1.2877²) = √5.5248 = 2.3505.
Normalized: cancel **0.7203**, my **0.4254**, order **0.5478**.

**The intuition:** "my" is in every document, so it gets the lowest weight. "cancel" is rare, so it gets the highest weight and identifies the intent.

## 4.4 The vectorizer settings that matter

| Setting | Effect | Typical start |
|---|---|---|
| `ngram_range=(1, 2)` | adds word pairs: "not happy" becomes its own feature | (1, 2) |
| `min_df=2` | drops terms seen in fewer than 2 documents (typos, IDs) | 2–5 |
| `max_df=0.9` | drops terms in more than 90% of documents | 0.9–1.0 |
| `max_features=50_000` | keeps the top terms by frequency | caps memory |
| `sublinear_tf=True` | uses 1 + log(tf), so "refund refund refund" doesn't dominate | often helps |
| `analyzer="char_wb", ngram_range=(3, 5)` | character n-grams **within word boundaries** | robust to typos (`ordr`) and Banglish spelling variants |
| `lowercase` | **ignored when you pass your own `preprocessor`** | lowercase inside your cleaner |

## 4.5 Sparse matrices

A 26k × 50k TF-IDF matrix would be 1.3 billion numbers if dense (~10 GB as float64). Each row has only ~10 non-zero entries, so scikit-learn stores it as **CSR sparse** (only the non-zero values and their positions).

- `X.nnz` is the number of stored non-zero values. Density = `X.nnz / (rows × cols)`.
- **Never call `.toarray()` on the full matrix.** Only on a few rows, for inspection.
- Linear models (LogisticRegression, LinearSVC) are fast on sparse input. Some models aren't (KNN on 50k dimensions).

## 4.6 HashingVectorizer

It maps each token through a hash function to one of 2^k columns, **with no vocabulary**.
- ✅ fixed memory, works on streams, no `fit` needed
- ❌ you can't map a column back to a word; collisions merge unrelated words; no IDF unless you add `TfidfTransformer`

Use it for huge or streaming data. Use TF-IDF when you need to explain which words drove a prediction.

## 4.7 Labels

- **Text labels → integers:** scikit-learn classifiers accept string labels directly. For PyTorch/HF you need `label2id` / `id2label` dictionaries (L7). Build them **once**, from a **sorted** label list, and save them with the model.
- `LabelEncoder` is for **targets only**. Don't use it for input features (it invents an order: `chat=0 < email=1 < web=2`).

## Practice L4

**Ex 4.1. Verify the worked example.** Fit `TfidfVectorizer()` on the 3-document corpus and check `idf_` and row 0 against 4.3 (to 4 decimals).

**Ex 4.2. Inspect the vocabulary** on Bitext: vocabulary size with defaults; with `min_df=2`; with `ngram_range=(1, 2)`; with `char_wb (3, 5)`. Record the sizes and matrix densities in a table.

**Ex 4.3. Token pattern.** Show a ticket whose meaning changes when single-character tokens are dropped. Fix it with `token_pattern`.

**Ex 4.4. Settings sweep.** On Bitext `intent`, train `TF-IDF → LogisticRegression` with 5 settings (default, bigrams, min_df=2, sublinear_tf, char_wb). Report accuracy *and* macro-F1. Pick the winner on a **validation** split, not the test split (you'll see why in L6).

**Ex 4.5. Explain a prediction.** For one test ticket, list the 5 features with the largest `tfidf_value × coefficient` for the predicted class.

## Self-check L4

<details><summary>1. Why does TF-IDF down-weight "my" and "order"?</summary>
IDF falls as document frequency rises. Words that appear in many documents can't tell the documents apart, so their weight drops toward the minimum (1.0 with smoothing).
</details>

<details><summary>2. When are char n-grams better than word n-grams?</summary>
With typos, spelling variants (Banglish has many: "kothay/kothai/kotha"), short texts and languages without clear word boundaries. The cost is many more features.
</details>

<details><summary>3. Why is removing stopwords risky for intent/sentiment?</summary>
Standard lists include negations ("not", "no", "never"). "I do not want to cancel" becomes "want cancel".
</details>

**Ready when:** you can compute TF-IDF for a 3-document corpus by hand, explain every vectorizer setting in 4.4, and justify the one you chose for ticket-tagger with a measured number.

---

# Level 5: Non-text features (numeric, categorical, boolean, datetime)

**Goal:** turn each structured column into model-ready features, and combine them with text in one transformer.

## 5.1 Numeric

| Transform | Formula | Use when |
|---|---|---|
| Standardize (`StandardScaler`) | (x − mean) / std | linear models, neural nets, distance-based models |
| Min-max (`MinMaxScaler`) | (x − min) / (max − min) | you need values in [0, 1]. Very sensitive to outliers |
| Robust (`RobustScaler`) | (x − median) / IQR | outliers present |
| `log1p` | ln(1 + x) | right-skewed, non-negative data (money, counts) |
| Binning (`KBinsDiscretizer`) | ranges → buckets | non-linear effects in linear models |

- **Note:** `StandardScaler` divides by the **population** std (ddof = 0), not the sample std (n − 1) you use in statistics. For x = [1, 2, 3, 4]: `scale_` = 1.1180, while `np.std(x, ddof=1)` = 1.2910. The difference shrinks as n grows and doesn't matter for models. It matters when you check results by hand.
- **Tree models** (random forest, gradient boosting) don't need scaling: splits depend only on order.
- Learned parameters (mean, std, min, max) **come from train only** → L6.

## 5.2 Categorical

| Encoding | Example (`channel`) | Use when | Trap |
|---|---|---|---|
| One-hot | `email → [1,0,0,0]` | few categories, any model | a category unseen at inference crashes unless `handle_unknown="ignore"` |
| Ordinal | `low=0, medium=1, high=2` | **truly ordered** values | wrong when there's no order (it invents distances) |
| Rare grouping | categories with < k rows → `"other"` | long tail | `OneHotEncoder(min_frequency=k)` does it |
| Hashing | category → hash bucket | very many categories (IDs, cities) | collisions, can't be explained |
| Target encoding | category → mean target value | high cardinality + strong signal | **leaks the target** unless cross-fitted. `TargetEncoder` in scikit-learn cross-fits inside `fit_transform` |

## 5.3 Booleans and missing indicators

- Boolean → 0/1. A nullable boolean with `<NA>` needs one of: impute, a third category, or a missing-indicator column.
- `SimpleImputer(strategy="median", add_indicator=True)` fills missing values *and* adds a 0/1 "was missing" column. That covers MNAR (L2.6).

## 5.4 Datetime features

A model can't use a raw timestamp. Extract the parts that carry signal:

| Feature | Example | Why |
|---|---|---|
| hour (local time!) | 14 | support load, urgency |
| day of week | 0–6 | weekend patterns |
| is_weekend | 0/1 | in Bangladesh the weekend is Fri–Sat, not Sat–Sun |
| hour as sin/cos | sin(2π·h/24), cos(2π·h/24) | 23:00 and 00:00 end up *close*, not 23 apart |
| time since previous event | days since the customer's last ticket | recency |

Extract hour and day **in the user's local time**. You stored UTC, so convert before extracting.

## 5.5 ColumnTransformer: everything in one object

```python
pre = ColumnTransformer([
    ("text", TfidfVectorizer(min_df=2), "text"),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["channel", "region"]),
    ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), ["order_amount"]),
])
```
- Each tuple is (name, transformer, columns). The text transformer gets a **single column name as a string**, not a list. A list would pass a 2-D table, and the vectorizer expects 1-D text.
- The outputs are placed side by side into one (sparse) matrix.
- Wrap it as `Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])`, so one `fit` learns everything from train only.

## Practice L5

**Ex 5.1. Scaling by hand.** For x = [1, 2, 3, 4], check `StandardScaler().scale_` = 1.1180 and compare it with `np.std(x, ddof=1)` = 1.2910.

**Ex 5.2. Skew.** Plot (or print quantiles of) cleaned `order_amount` before and after `log1p`. Explain what changed.

**Ex 5.3. Encoders.** One-hot `channel` and `region`; ordinal-encode `priority` with an explicit order. Show that a new category at inference (`channel="whatsapp"`) is ignored, not a crash.

**Ex 5.4. Datetime.** From UTC `created_at`, add local hour, day of week, Bangladesh weekend flag, and hour sin/cos. Check: 23:00 and 00:00 should be close in (sin, cos) space.

**Ex 5.5. Mixed model.** Build the `ColumnTransformer` + `LogisticRegression` pipeline on cleaned `messy_tickets` to predict `intent` from text + channel + amount. Compare macro-F1 for text-only vs text + metadata. Does the metadata help? (Honest answer for this dataset: probably not. The metadata was generated independently of the intent. Learning to *show* that a feature doesn't help is part of the skill.)

## Self-check L5

<details><summary>1. Why does one-hot need handle_unknown="ignore" in production?</summary>
Real traffic brings categories you never saw in training (a new channel). Without it, `transform` raises and the request fails. With it, the unseen category becomes all zeros.
</details>

<details><summary>2. Why is naive target encoding leakage?</summary>
Each row's encoding includes its own target value. With rare categories, the feature practically contains the answer, so training scores look great and real performance doesn't match. Cross-fitting encodes each fold using only the other folds.
</details>

<details><summary>3. Why encode hour as sin/cos?</summary>
As a plain number, 23 and 0 are 23 apart, but in time they're 1 hour apart. Putting the hour on a circle keeps neighbors close.
</details>

**Ready when:** you can build a `ColumnTransformer` for text + categorical + numeric + datetime columns from memory, and justify each encoder choice.

---

# Level 6: Splits, leakage and pipelines

**Goal:** get evaluation numbers you can trust, by splitting correctly and making leakage structurally impossible.

## 6.1 Leakage: the five kinds

| Kind | Example | Symptom |
|---|---|---|
| **Duplicate leakage** | the same ticket text in train and test | test score far above real-world performance |
| **Preprocessing leakage** | scaler/vocabulary/imputer fitted on all the data | slightly optimistic scores |
| **Target leakage** | a feature that's only known *after* the label (`resolution_code` when predicting intent) | near-perfect scores |
| **Group leakage** | the same customer in train and test | the model learns customers, not intents |
| **Temporal leakage** | random split on time-ordered data | the model "sees the future" |

**In this course's dataset:** after cleaning (Ex 6.1), **2,760** rows contain only **1,242** distinct texts, and only **594** once order IDs are masked. With a random 80/20 split, **56.5%** of test texts appear word for word in train. That's why deduplication **before** splitting matters so much.

## 6.2 Split strategies

| Strategy | scikit-learn | Use when |
|---|---|---|
| Random + stratified | `train_test_split(stratify=y)` | independent rows, imbalanced classes |
| Group | `GroupShuffleSplit`, `StratifiedGroupKFold` | several rows per customer/document/patient |
| Time | sort by time and cut; `TimeSeriesSplit` | the model predicts the future (most production systems) |

**Three sets, three jobs:**
- **train:** fit everything.
- **validation:** choose settings (the vectorizer, C, the threshold).
- **test:** evaluate **once**, at the end. If you choose anything using test scores, the test set becomes a validation set and your reported number is optimistic.

Cross-validation (`StratifiedKFold`) can replace the separate validation set when data is small.

## 6.3 Pipelines make leakage hard

```python
pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
scores = cross_val_score(pipe, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro")
```
`cross_val_score` re-fits the *whole pipeline* (vectorizer included) on each fold's training part, so the vocabulary never sees that fold's validation rows.

**What goes where:**

| Step | Where | Why |
|---|---|---|
| Hand-written rules (strip, map, mask, parse) | before the split, plain functions | they learn nothing from the data |
| Deduplication | before the split | stops duplicate leakage |
| Imputer, scaler, vectorizer, encoder | **inside** the Pipeline | they learn from data → train only |
| Resampling (oversampling) | inside CV, train folds only | oversampling before the split copies rows into test |

## 6.4 Custom transformers

- **Stateless** (no learning): `FunctionTransformer(clean_text_series)`.
- **Stateful** (learns in `fit`): a class inheriting `BaseEstimator, TransformerMixin`, with `fit(X, y=None)` that stores learned values in attributes ending in `_` (for example `self.vocab_`) and returns `self`, and `transform(X)` that uses them.
- Arguments go in `__init__` and are stored unchanged (scikit-learn's `clone` and grid search depend on this).

## 6.5 Class imbalance

| Fix | How | Note |
|---|---|---|
| Class weights | `LogisticRegression(class_weight="balanced")` | first thing to try. No data copied |
| Resampling | over/under-sample the training data only | never before the split |
| Better metric | macro-F1, per-class recall | accuracy hides minority-class failure |
| Threshold tuning | choose the decision threshold on validation | for binary/one-vs-rest decisions |

## 6.6 Label quality

- Labels from humans are noisy. Conflicting duplicates (L2.7) are the visible part.
- Check label agreement on a sample: re-label 100 rows yourself and measure agreement.
- Your model can't reliably be more accurate than the labels are consistent.

## Practice L6

**Ex 6.1. Measure duplicate leakage.** Clean `messy_tickets` like this: drop exact duplicate rows → `ftfy` → strip/lower/collapse spaces → drop rows whose text is blank or `"n/a"`, or whose intent is blank.
(a) Random stratified 80/20 split (`random_state=42`): what % of test texts appear verbatim in train?
Expected: **2,760** rows, **1,242** distinct texts (**594** after masking `#digits`), **56.5%** overlap.
(b) Dedup by normalized text (with your conflicting-label policy) **then** split. Overlap must be 0%.
(c) Train TF-IDF + LR on both and compare macro-F1. **Honest note:** this dataset is template-generated, so both scores sit near the ceiling (I measured 0.991 vs 1.000) and the gap you'd expect doesn't show up. The lesson is that (a)'s number measures *memorization of seen texts* while (b)'s measures *generalization to new texts*. On real, varied data, (a) overstates performance. Report the overlap %, not just the score.

**Ex 6.2. Preprocessing leakage.** Fit `TfidfVectorizer` on all the data vs on train only, then compare test macro-F1. The difference is usually small. Write down why it still matters (it grows with small data and rare words).

**Ex 6.3. Group split.** Split by `customer_id` with `GroupShuffleSplit`. Assert in a test that no customer appears in both train and test.

**Ex 6.4. Time split.** Sort by `created_at`, train on Jan–Aug, test on Sep–Oct. Compare with a random split.

**Ex 6.5. Custom transformer.** Write a stateful `RareTokenMasker`: `fit` learns tokens seen fewer than k times in train, and `transform` replaces them with `<RARE>`. Put it in a Pipeline and run `cross_val_score`. Then write a test that `fit` on train doesn't change when test rows are added to `transform`.

**Ex 6.6. Fix ticket-tagger's split.** Check that ticket-tagger's `data.py` deduplicates before the split, and add a test asserting **no normalized text appears in both train and test**.

## Self-check L6

<details><summary>1. Which steps can safely run before the split?</summary>
Rules that don't learn from the data: parsing, normalization, mapping, masking, deduplication, dropping invalid rows. Anything with a `fit` (imputer, scaler, vectorizer, encoder, resampler) goes after the split, inside the pipeline.
</details>

<details><summary>2. You get 99.8% on a test set. What do you check first?</summary>
Duplicates or near-duplicates across train and test, target-leaking features, group overlap (same customer/document), and whether test rows were used to choose settings. Then compare with a dummy baseline.
</details>

<details><summary>3. Why do production systems usually need time-based splits?</summary>
Models are used on future data. Language, products and user behavior drift over time. A random split mixes the future into training and overstates how well the model will do after deployment.
</details>

**Ready when:** for any dataset you can name the leakage risks, choose the split strategy with a reason, and build a pipeline where leakage through preprocessing is impossible by construction.

---

# Level 7: Modern NLP preprocessing (transformers, LLMs, RAG)

**Goal:** prepare text for transformer models, fine-tuning datasets and retrieval systems.

## 7.1 Subword tokenization

Transformers split text into **subwords** from a fixed vocabulary (30k–250k pieces), so no word is truly out-of-vocabulary.

| Algorithm | Used by | Idea |
|---|---|---|
| BPE (byte pair encoding) | GPT family, LLaMA, many LLMs | repeatedly merge the most frequent pair of symbols |
| WordPiece | BERT | like BPE, but merges by likelihood gain. Continuation pieces start with `##` |
| Unigram (SentencePiece) | T5, XLM-R, mBERT-style multilingual models | start large, prune pieces by likelihood. Treats the text as a raw stream (a `▁` marks spaces) |

Illustration of the WordPiece style (the real pieces depend on the vocabulary, so check them in Ex 7.1): `"unrefundable"` → `un`, `##ref`, `##und`, `##able`.

**Tokenizer facts that bite:**
- **Always use the model's own tokenizer** (`AutoTokenizer.from_pretrained(same_model_name)`). A different tokenizer means wrong IDs and garbage output.
- **Token count ≠ word count.** English is typically ~1.3 tokens/word on modern tokenizers. Bangla often costs several times more (you'll measure it in S32). Cost, context limits and latency all scale with tokens.
- Special tokens: `[CLS]`, `[SEP]`, `[PAD]`, `<s>`, `</s>`, `<|eot_id|>`. The tokenizer adds them. Don't type them into your text.

## 7.2 Padding, truncation, attention masks

```python
enc = tok(texts, truncation=True, max_length=128)
```
Converts texts to token IDs and cuts anything longer than 128 tokens. Leave padding to the data collator.

- **Attention mask:** 1 = real token, 0 = padding. It tells the model to ignore the padding.
- **Dynamic padding** (`DataCollatorWithPadding`): pad each *batch* to its longest item, not the whole dataset to 512. This is often a large speed-up on short texts like tickets.
- **Choosing `max_length`:** tokenize the training texts, look at the length distribution, and pick about the **95th–99th percentile**. Report how many examples get truncated.
- **Truncation side:** for tickets the start usually carries the intent. For long documents, consider head + tail, or chunking (7.5).

## 7.3 Hugging Face `datasets`

| Task | Method |
|---|---|
| load | `load_dataset("csv", data_files=...)` or a Hub name |
| clean / tokenize | `.map(fn, batched=True)` (batched is much faster) |
| filter | `.filter(lambda ex: len(ex["text"]) > 0)` |
| labels | `.class_encode_column("intent")` → a `ClassLabel` with names |
| stratified split | `.train_test_split(test_size=0.2, stratify_by_column="intent", seed=42)` (needs a `ClassLabel` column) |
| save / version | `.save_to_disk()`, or push to the Hub with a version tag |

Build `label2id`/`id2label` from `ClassLabel.names` and pass them to the model config, so saved models predict names, not numbers.

## 7.4 Instruction and chat formatting (fine-tuning data)

- Fine-tuning data is usually **JSONL**: one example per line, e.g. `{"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]}`.
- Turn messages into model input with `tok.apply_chat_template(messages, tokenize=False)`. **Never build the prompt format by hand.** Each model family uses different special tokens, and a mismatch silently hurts quality.
- Only the assistant tokens should usually count in the loss ("completion-only" training). The TRL library handles this in S35.
- Validate every line: valid JSON, roles alternate, no empty content, within the token limit. Quarantine the failures (L2.9).

## 7.5 Chunking for RAG

| Strategy | How | Good for |
|---|---|---|
| Fixed size + overlap | e.g. 300–500 tokens, 10–20% overlap | uniform text. A starting point |
| Structural / recursive | split on headings → paragraphs → sentences, then merge up to the size limit | documents with structure (most real docs) |
| Semantic | split where the embedding similarity between sentences drops | topic-shifting text. Costs more |

- **Measure in tokens, not characters**, with the *embedding model's* tokenizer.
- **Keep metadata on every chunk:** source, section/heading, page, position, timestamp. Retrieval filters and citations need it (S7, S12).
- Chunk size is a **hyperparameter**. Pick it by retrieval evaluation (recall@k), not by habit.

## 7.6 Dedup and filtering at scale

- **Exact:** hash the normalized text (`hashlib.sha1`) and keep the first copy of each hash.
- **Near-duplicate:** MinHash + LSH (the `datasketch` library). It estimates Jaccard similarity of word/char shingles without comparing every pair. A typical threshold is 0.8 (S32).
- **Quality filters:** length bounds, symbol-to-word ratio, repeated-line ratio, language/script ID. Report the % removed by each filter.
- **Contamination:** check that your eval/test examples don't appear (exact or n-gram overlap) in your training data. Inflated LLM benchmark scores often come from this.

## Practice L7

**Ex 7.1. Tokenizer exploration.** With `bert-base-uncased` and one multilingual tokenizer (e.g. `xlm-roberta-base`), tokenize 5 English tickets, 3 Banglish and 2 Bangla. Report tokens per word for each group.

**Ex 7.2. max_length from data.** Tokenize all Bitext instructions. Report p50/p95/p99/max token length, choose `max_length`, and report the % truncated.

**Ex 7.3. HF datasets pipeline.** Load Bitext with `datasets`, `class_encode_column("intent")`, stratified split, batched tokenization, and save it. Check that the label counts per split match the stratified proportions.

**Ex 7.4. Chat-format JSONL.** Convert 100 Bitext rows to `messages` JSONL (user = instruction, assistant = response). Write a validator that rejects malformed lines, and render 1 example with `apply_chat_template` for a small open model.

**Ex 7.5. Chunker.** Write a recursive chunker (headings → paragraphs → sentences) with a token limit and overlap, keeping `source`, `section` and `chunk_index` metadata. Test it: no chunk over the limit, and the chunks concatenated (minus overlap) recover the text.

**Ex 7.6. Near-dup detection.** Use MinHash (word 3-grams, threshold 0.8) on Bitext instructions. How many near-duplicate clusters are there? Compare with the exact-dedup count from ticket-tagger.

## Self-check L7

<details><summary>1. Why is dynamic padding faster?</summary>
Attention cost grows with sequence length. Padding every example to 512 when most tickets are about 20 tokens wastes most of the compute. Padding per batch to that batch's longest example removes most of the waste.
</details>

<details><summary>2. Why use apply_chat_template instead of writing the prompt format yourself?</summary>
Each model family was trained on a specific format with special tokens. A small mismatch (a missing token, wrong newlines) doesn't raise an error. It just quietly makes the model worse.
</details>

<details><summary>3. How do you choose a chunk size?</summary>
By evaluating retrieval (e.g. recall@k against a golden question set) over a few sizes. Constraints: the embedding model's max input length, and the LLM's context budget for k chunks.
</details>

**Ready when:** you can take raw text to a tokenized, stratified, versioned HF dataset; produce validated chat-format JSONL; and chunk documents with metadata, all with tests.

---

# Level 8: Production-grade preprocessing

**Goal:** preprocessing that is tested, validated, reproducible, observable, and *identical* between training and serving.

## 8.1 One code path for training and serving

**Train/serve skew** happens when training and serving preprocess differently (for example, training lowercases and the API doesn't). The model then sees inputs it never saw in training, and **no error is raised**.

Fixes:
- Put preprocessing **inside** the saved Pipeline (`joblib.dump(pipe, ...)`), so serving calls `pipe.predict(raw_text)`.
- Rules that run outside the Pipeline (parsing request JSON) live in **one module** that both training and the API import.
- Test it: `predict` on the raw training text and on the same text sent through the API must give identical outputs.

## 8.2 Validate at the boundaries

| Boundary | Tool (free) | What to check |
|---|---|---|
| Data coming in (files, tables) | `pandera` DataFrame schemas | columns, dtypes, ranges, allowed values, uniqueness, null limits |
| API requests | `pydantic` models (S2) | types, lengths, required fields |
| Model outputs | `pydantic` / assertions | allowed labels, probability ranges |

Example schema rules for cleaned tickets: `ticket_id` unique · `channel ∈ {email, chat, phone, web}` or null · `0 ≤ order_amount < 100000` · `created_at` within the export period · `text` non-empty · `intent` ∈ the known label set.

**Fail loudly, or quarantine. Never pass bad data on silently.** Choose per check: a schema change → fail the job; a few bad rows → quarantine them and alert when they exceed a threshold.

## 8.3 Reproducibility and versioning

- **Seeds** everywhere randomness appears (split, model, sampling).
- **Pinned dependencies:** `uv.lock` is committed.
- **Data version:** record the SHA-256 of each input file, plus row counts, in a `metadata.json` saved next to the model. DVC (free) adds full data versioning (S22).
- **Deterministic order:** sort before operations that depend on order (`drop_duplicates(keep="first")` depends on file order).
- The same commit + data hash + seed must reproduce the same metrics.

## 8.4 Testing preprocessing

| Test type | Example |
|---|---|
| Unit, with a table of cases | each cleaning rule (L3.9) |
| Property-based (`hypothesis`) | for *any* string: the cleaner doesn't crash, the output has no double spaces, it's idempotent |
| Golden file | 50 raw rows → saved expected output. Any change shows up in the diff |
| Schema | the pipeline output passes the pandera schema |
| Invariants | no text shared between train and test; label set unchanged; row-count accounting adds up (input = clean + quarantine) |

## 8.5 Observability

Log per run, as structured data: input rows, rows per quarantine reason, % coerced per column, final rows, label distribution, the duration of each step.
**Never log raw text that could contain personal data.** Log counts, IDs or masked text.

## 8.6 Drift monitoring (after deployment)

| Signal | How |
|---|---|
| Numeric distribution shift | **PSI** = Σᵢ (aᵢ − eᵢ) · ln(aᵢ / eᵢ) over bins, where e = training share and a = live share |
| Categorical shift | unseen-category rate; PSI over categories |
| Text shift | average length, % out-of-vocabulary tokens, % new script/language |
| Data quality | quarantine rate per reason over time |

PSI rule of thumb (an industry convention, not a law): < 0.1 stable · 0.1–0.25 watch · > 0.25 investigate.
Worked example: training bins [0.25, 0.25, 0.25, 0.25], live bins [0.10, 0.20, 0.30, 0.40] → PSI = **0.2282** (watch zone). Avoid empty bins: add a small ε, otherwise ln(0) is undefined.

## 8.7 Performance (when the data gets big)

| Problem | Fix |
|---|---|
| Slow CSV loading | Parquet + `usecols`; `pyarrow` engine |
| High memory | `category` dtype for repeated strings; smaller numeric dtypes; `chunksize` streaming |
| Slow row-wise `apply` | vectorized `.str` / NumPy; batched `map` in HF datasets |
| Doesn't fit on one machine | DuckDB (SQL on Parquet, one machine), then Polars, then PySpark (S32) |

**Measure first:** `df.memory_usage(deep=True)`, `time.perf_counter`, and `cProfile` (S20).

## 8.8 Privacy

- Mask personal data **before** anything is stored, logged or sent to an external API (L3.5; Presidio in S12).
- Keep raw data separate from features, with stricter access.
- Document the data: source, license (Bitext is `cdla-sharing-1.0`), what's personal, retention.

## 8.9 Production checklist

- [ ] Raw-first loading, with explicit missing markers
- [ ] One tested cleaner per column; counts reported for each rule
- [ ] Quarantine with reasons; input = clean + quarantine
- [ ] Dedup (exact + normalized) before the split; conflicting-label policy written down
- [ ] Split strategy chosen for a reason (random/group/time); no-overlap test
- [ ] Everything that learns from data is inside a Pipeline
- [ ] Schema validation on input and output
- [ ] Saved artifact = Pipeline + label map + metadata (data hash, seed, versions, metrics)
- [ ] Serving uses the same Pipeline; skew test passes
- [ ] Structured logs with no raw personal data
- [ ] Drift metrics defined (PSI, unseen-category rate, text length)

## Practice L8

**Ex 8.1. Schema.** Write a pandera schema for cleaned `messy_tickets` that enforces 8.2. Run it on your cleaned data, then break one rule on purpose and check that it fails.

**Ex 8.2. Property tests.** Use `hypothesis` to test `clean_text_v2`: no crash, idempotent, no leading/trailing whitespace, for arbitrary Unicode text.

**Ex 8.3. Golden file.** Freeze 50 raw → clean pairs. Change one cleaning rule and watch the test catch it.

**Ex 8.4. Artifact + metadata.** Save `pipeline.joblib` + `labels.json` + `metadata.json` (data SHA-256, row counts, seed, library versions, metrics). Reload it in a fresh process and reproduce the test metrics exactly.

**Ex 8.5. Skew test.** Write a test: prediction from the saved pipeline on raw text equals the prediction from the code path your CLI uses.

**Ex 8.6. PSI.** Implement `psi(expected, actual, bins=10)` with ε-smoothing. Check the worked example (0.2282). Compute it for `order_amount`, Jan–Aug vs Sep–Oct.

**Ex 8.7. Scale.** Make Bitext 10× bigger (concatenate copies), then compare load time and memory: CSV vs Parquet, `str` vs `category` for `intent`.

## Self-check L8

<details><summary>1. What is train/serve skew, and why is it dangerous?</summary>
Different preprocessing in training and serving. The model gets inputs that differ from what it learned on, quality drops, and nothing errors. You only notice from metrics, usually late.
</details>

<details><summary>2. When should a data check fail the job, and when should it quarantine rows?</summary>
Fail on structural problems (missing columns, a type change, an over-threshold bad-row rate): continuing would produce garbage. Quarantine individual bad rows when the rate is within normal bounds, and alert on trends.
</details>

<details><summary>3. What must you save with a model to make it reproducible?</summary>
The fitted pipeline (preprocessing included), the label mapping, the code version (commit), dependency versions (the lock file), the data version (a hash), seeds, and the metrics you got.
</details>

**Ready when:** your preprocessing passes the 8.9 checklist, and you can explain each item in an interview with an example from your own code.

---

# Capstone: production `data.py` for ticket-tagger (this closes the loop to S1)

Bring everything back to the project you paused.

**Deliverables**
1. `src/ticket_tagger/data.py`: raw-first load → validate columns → `clean_text_v2` → dedup (exact + normalized) → conflicting-label policy → quarantine with reasons → stratified split → a report dictionary.
2. `src/ticket_tagger/text.py`: `clean_text_v2` with masks; idempotent.
3. Tests: per-rule cleaning cases, idempotency, a property test, split-size test, class-coverage test, **no-text-overlap test**, row accounting (input = clean + quarantine).
4. The pipeline is saved together with `metadata.json` (data hash, counts, seed).
5. A README section, "Data", with the counts table (raw → dedup → quarantine → train/test).

**Acceptance**
- `uv run pytest` and `uv run ruff check` are green in CI, with no dependency on `data/`.
- The report's numbers are reproducible from a clean clone + the downloaded CSV.

**Your measured number:** "Deduplication removed X% of Bitext rows. Macro-F1 on the leak-free split = Y (vs Z on a naive random split)." That's a resume-grade sentence: it shows you know what makes an evaluation trustworthy.

---

# Appendix A: Gotchas reference

| Gotcha | Symptom | Fix |
|---|---|---|
| `and`/`or` on Series | `ValueError: truth value … ambiguous` | `&`, `\|`, parentheses |
| `== np.nan` | always False | `.isna()` |
| default `read_csv` NA strings | `"NA"` (North America) becomes missing | `keep_default_na=False` |
| `astype(bool)` on strings | `"no"` → True | explicit map → `boolean` |
| int column + one missing value | becomes float | `Int64` |
| `to_numeric(errors="coerce")` | bugs hidden as NaN | count the coerced values |
| guessed date formats | day/month swapped | explicit format per pattern |
| naive + aware datetimes together | `Mixed timezones detected` | localize naive values explicitly |
| chained assignment (pandas 3) | the update doesn't happen | `.loc[mask, col] = v` |
| merge with duplicate keys | rows multiply | `validate="many_to_one"` |
| custom `preprocessor` in TfidfVectorizer | `lowercase=True` is ignored | lowercase in the cleaner |
| default `token_pattern` | 1-character tokens dropped | `r"(?u)\b\w+\b"` |
| stopword lists | "not" removed | don't remove, or customize the list |
| fit on all the data | optimistic scores | Pipeline + CV |
| duplicates across the split | far too optimistic scores | dedup before the split + overlap test |
| `LabelEncoder` on features | made-up order | `OneHotEncoder` |
| lambda inside a Pipeline | joblib can't save it | module-level function |
| hand-written chat prompt format | silent quality loss | `apply_chat_template` |
| removing non-ASCII | Bangla deleted | Unicode-aware rules |

# Appendix B: Interview questions (answer them out loud, then check the level)

1. Walk me through how you'd clean a column of prices from 3 countries. (L2.4)
2. What's the difference between MCAR, MAR and MNAR, and why does it change your imputation? (L2.6)
3. Your text classifier gets 99% on test and 70% in production. List the causes in order of likelihood. (L6.1, L8.1)
4. When would you *not* lowercase text? (L3.8)
5. Explain TF-IDF and compute it for a tiny corpus. (L4.3)
6. How do you encode a categorical feature with 50,000 values? (L5.2)
7. Which preprocessing steps go before the split and which after, and why? (L6.3)
8. How do you choose `max_length` for a transformer? (L7.2)
9. How do you detect near-duplicate documents in 10M texts? (L7.6)
10. What do you save with a model so that you can reproduce it a year later? (L8.3)
11. How do you detect that production data has drifted? (L8.6)
12. What is train/serve skew, and how do you prevent it structurally? (L8.1)

# Appendix C: Free references

- pandas user guide: IO tools, Working with text data, Missing data, Copy-on-Write, Time series (pandas.pydata.org/docs)
- scikit-learn user guide: "Preprocessing data", "Feature extraction → Text", "Pipelines and composite estimators", "Common pitfalls" (scikit-learn.org)
- Python docs: "Regular Expression HOWTO", "Unicode HOWTO"
- Hugging Face LLM course: tokenizers and datasets chapters (huggingface.co/learn)
- `ftfy`, `pandera`, `datasketch`, `hypothesis` documentation
