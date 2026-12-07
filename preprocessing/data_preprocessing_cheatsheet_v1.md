# Data Preprocessing Cheatsheet: searchable

> **Source:** `data_preprocessing_course_v1.md` (L0–L8) · **Version:** v1 (2026-12-07)
> **Checked on:** Python 3.13, pandas 3.0.5, scikit-learn 1.9.1, pandera 0.36. Hugging Face snippets (TOK-*, HF-*) were not run.
> **Conventions:** `df` = DataFrame, `s` = Series, `raw` = the raw-first load (all strings, see LOAD-2).

---

## 0. How to search this file

### Anatomy of an entry

| Line | Looks like | Purpose |
|---|---|---|
| heading | **### DATE-2 · Parse one pattern with an explicit format** | ID + the task in plain words |
| tag line | **@date fn:to_datetime arg:format arg:errors !trap — parse convert strptime** | every searchable tag, one line |
| code | a short snippet | the syntax |
| bullets | one per line or block | what it does, in plain words |

On the tag line, each tag is wrapped in backticks and they always come in this order: **@topic → fn: → arg: → err: → !trap → plain keywords**.
In this section, examples are written **without** backticks on purpose, so an exact search (below) never lands here.

### The query pattern

**Exact hit = wrap the tag in backticks** (raw-text views: the VS Code editor, grep/rg, any plain-text editor). Type the backticks too, e.g. \`fn:merge\`.
Backtick-wrapped tags exist only on tag lines and section headings, so the first hit is the entry (or the start of its section).
**Prefix search = no backticks.** Broader, and the only mode that works in a rendered view (GitHub, a Markdown preview), because rendering hides the backticks.

| You know… | Type (exact) | Type (prefix, broader) | Finds |
|---|---|---|---|
| the area | **\`@date\`** | **@date** | all date entries |
| the function / method / class | **\`fn:to_numeric\`** | **fn:to_** | entries that use it |
| an accessor family | — | **fn:str.** or **fn:dt.** | all .str / .dt methods |
| a parameter | **\`arg:errors\`** | **arg:err** | entries that use that argument |
| an error or warning you got | **\`err:ambiguous\`** | **err:** | the entry that explains and fixes it |
| "what can go wrong here?" | **\`!trap\`** | **!trap** | every pitfall |
| an ID from the index or the trap table | **NUM-1 ·** | **NUM-** | that entry / that section |
| only the task | — | plain words: **timezone**, **duplicate**, **coerce** | headings and keyword tails |

**Guessing a tag name without looking** (the naming rules):
- Drop the module/object prefix: pd.to_datetime → **fn:to_datetime**, df.merge → **fn:merge**, np.log1p → **fn:log1p**.
- Keep the accessor: s.str.strip() → **fn:str.strip**, s.dt.tz_convert → **fn:dt.tz_convert**.
- Classes keep their exact name: **fn:TfidfVectorizer**, **fn:ColumnTransformer**.
- Error keys are 1–3 distinctive words from the message, joined by "-": "Mixed timezones detected" → **err:mixed-timezones**.
- Not sure of the name? Search the bare name (**to_numeric**): the index (section 27) lists every function, argument and error key with its entry IDs.

### AND search (regex)

All tags sit on one line in a fixed order, so a regex can combine them (VS Code: Ctrl+F, then turn on the .* button):

| Want | Regex |
|---|---|
| number traps | `@num.*!trap` |
| date entries that use errors= | `@date.*arg:errors` |
| two tags in any order | `^(?=.*@text)(?=.*fn:str\.replace)` |

### Where to search

- **VS Code:** Ctrl+F with the patterns above. Ctrl+Shift+O lists every heading; type a task word to filter.
- **Terminal:** add these two functions to `~/.bashrc` (change the path):

```bash
CS=~/preprocessing-lab/docs/data_preprocessing_cheatsheet_v1.md
cs()  { grep -n -B1 -A15 -F -- "\`$1\`" "$CS"; }   # exact tag:  cs fn:merge   cs @date   cs '!trap'
csp() { grep -n -A15 -P -i -- "$1" "$CS"; }     # prefix/regex/words:  csp 'fn:str\.'   csp '@num.*!trap'   csp timezone
```
- `cs` wraps your query in backticks, so it prints only exact tag hits: the heading above (`-B1`) and the 15 lines after (the whole entry).
- `csp` is a case-insensitive Perl-style regex search (`-P`, so lookaheads work) for prefixes, AND patterns and plain words. Quote `!trap` in bash (`'!trap'`), because `!` is special there.

- **This Claude Project:** ask "cheatsheet: fn:merge" or "cheatsheet entries tagged @date".

### Topic map

| Topic tag | Covers | Course |
|---|---|---|
| @load | read/write CSV, JSON(L), Parquet, Excel, BOM | L0.4 |
| @inspect | first-look checklist, counts | L0.5 |
| @types | Python type traps, pandas dtypes | L0.2–0.3 |
| @select | columns, rows, .loc, .iloc, masks | L1.1–1.2 |
| @str | .str accessor methods | L1.3 |
| @col | new columns, map, apply, chaining | L1.3 |
| @cow | Copy-on-Write, chained assignment | L1.4 |
| @group | groupby, agg, transform | L1.5 |
| @merge | merge, concat | L1.6 |
| @reshape | pivot_table, melt | L1.7 |
| @cat | category cleaning, ordered categories | L2.2 |
| @bool | boolean parsing | L2.3 |
| @num | numbers, money, integers with gaps | L2.4 |
| @date | dates, formats, timezones | L2.5 |
| @missing | missing values, imputation | L2.6 |
| @dup | duplicates, ID collisions, label conflicts | L2.7 |
| @outlier | domain ranges, IQR, z-score, clip, log | L2.8 |
| @quarantine | quarantine + per-rule report | L2.9–2.10 |
| @text | encoding, Unicode, HTML, masking, Bangla | L3 |
| @regex | regex syntax and patterns | L3.3, 3.5 |
| @tfidf | tokenizing, CountVectorizer, TF-IDF, sparse, labels | L4 |
| @feat | scaling, encoders, datetime features, ColumnTransformer | L5 |
| @split | splits, leakage checks, CV, Pipeline, custom transformers | L6 |
| @hf | HF tokenizers, datasets, chat JSONL, chunking, near-dup | L7 |
| @prod | validation, artifacts, tests, logs, drift, performance | L8 |

---

## 1. Load and save `@load`

### LOAD-1 · Read a CSV the default way (pandas guesses)
`@load` `fn:read_csv` `!trap` — open import file csv default
```python
df = pd.read_csv("data/messy_tickets.csv")
```
- pandas guesses each column's dtype and turns about 20 strings (`""`, `"NA"`, `"N/A"`, `"null"`, `"NaN"`, `"None"`, …) into NaN.
- Trap: `region = "NA"` (North America) becomes missing.

### LOAD-2 · Read a CSV raw-first (every cell as the exact string)
`@load` `fn:read_csv` `arg:dtype` `arg:keep_default_na` — raw strings no auto-NaN messy data
```python
raw = pd.read_csv("data/messy_tickets.csv", dtype=str, keep_default_na=False)
```
- `dtype=str`: nothing is converted. `keep_default_na=False`: nothing becomes NaN, so `""` stays `""`.
- You decide per column what "missing" means. Use this for any messy or human-made export.

### LOAD-3 · Useful `read_csv` arguments
`@load` `fn:read_csv` `arg:usecols` `arg:nrows` `arg:encoding` `arg:sep` `arg:na_values` `arg:chunksize` `arg:engine` — options big file european csv bom latin-1
```python
pd.read_csv(path, usecols=["text", "intent"])     # only these columns
pd.read_csv(path, nrows=1000)                     # first 1,000 rows (quick look)
pd.read_csv(path, encoding="utf-8-sig")           # strip a BOM; "latin-1" for old Windows exports
pd.read_csv(path, sep=";")                        # European CSV
pd.read_csv(path, na_values=["-", "none"])        # extra missing markers
pd.read_csv(path, engine="pyarrow")               # faster parser
```
- Each line is one option. They can be combined in one call.

### LOAD-4 · Stream a file that doesn't fit in memory
`@load` `fn:read_csv` `arg:chunksize` — large file streaming batches out of memory
```python
for chunk in pd.read_csv(path, chunksize=100_000, dtype=str, keep_default_na=False):
    process(chunk)
```
- Each `chunk` is a DataFrame of up to 100,000 rows. Only one chunk is in memory at a time.

### LOAD-5 · Read JSON, JSON Lines, Parquet, Excel
`@load` `fn:read_json` `fn:read_parquet` `fn:read_excel` `arg:lines` — jsonl api dump hugging face excel xlsx
```python
pd.read_json("dump.json")                 # JSON array
pd.read_json("data.jsonl", lines=True)    # one JSON object per line
pd.read_parquet("data.parquet")           # typed, compressed, columnar
pd.read_excel("file.xlsx")                # needs openpyxl
```

### LOAD-6 · Read JSON Lines without type guessing
`@load` `fn:read_json` `arg:dtype` `arg:convert_dates` `!trap` — leading zeros lost jsonl id becomes int
```python
df = pd.read_json("raw.jsonl", lines=True, dtype=False, convert_dates=False)
```
- By default `read_json` converts number-like strings (`"001"` → `1`) and parses columns named like dates (`created_at`, `*_time`, `date`, …) into datetimes. Both checked on pandas 3.0.5.
- `dtype=False, convert_dates=False` keeps the strings as they were (the JSON equivalent of raw-first).

### LOAD-7 · Save to JSON Lines and Parquet
`@load` `fn:to_json` `fn:to_parquet` `fn:to_csv` `arg:orient` `arg:lines` `arg:index` — write export save file
```python
df.to_json("out.jsonl", orient="records", lines=True, force_ascii=False)
df.to_parquet("out.parquet", index=False)
df.to_csv("out.csv", index=False)
```
- `orient="records", lines=True`: one row = one JSON object per line. `force_ascii=False` keeps Bangla readable.
- Parquet stores the dtypes, so they come back unchanged. CSV doesn't.
- `index=False`: don't write the row index as an extra column.

### LOAD-8 · A column "doesn't exist" but you can see it (BOM)
`@load` `err:keyerror-bom` `!trap` — byte order mark invisible character first column KeyError
```python
df.columns = df.columns.str.replace("\ufeff", "", regex=False)
```
- A UTF-8 BOM makes the first column name `"\ufeffticket_id"`. pandas' `read_csv` strips it. Python's `open()` + `csv` does not (use `encoding="utf-8-sig"` there).
- This line removes it from column names if it slipped through.

---

## 2. Inspect `@inspect`

### INSP-1 · First-look checklist (run in this order)
`@inspect` `fn:shape` `fn:head` `fn:sample` `fn:info` `fn:isna` `fn:nunique` `fn:value_counts` `fn:describe` `fn:duplicated` — overview explore eda first look
```python
df.shape                                  # 1. rows, columns
df.sample(10, random_state=0)             # 2. random rows (head() shows sorted first rows)
df.info()                                 # 3. dtypes + non-null counts
df.isna().sum()                           # 4. missing per column
df.nunique()                              # 5. IDs vs categories vs free text
df["channel"].value_counts(dropna=False)  # 6. every spelling, including NaN
df.describe()                             # 7. numeric ranges (after parsing)
df.duplicated().sum()                     # 8. whole-row duplicates
```
- Write the findings into a data report (intended type · problems · proposed fix). Don't fix anything yet.

### INSP-2 · Count blanks in a raw-first load
`@inspect` `fn:str.strip` `fn:eq` `fn:isin` `!trap` — empty string whitespace only n/a missing text count
```python
(raw["text"] == "").sum()                        # truly empty
(raw["text"].str.strip() == "").sum()            # empty or spaces only
raw["text"].str.strip().str.lower().isin(["", "n/a", "null", "none", "-"]).sum()
```
- In a raw-first load, missing values are strings, so `isna()` returns 0. Count them as strings.
- Line 3 counts every string you decided means "missing".

### INSP-3 · Count all distinct values of several columns
`@inspect` `fn:value_counts` `fn:nunique` — spellings variants categories levels
```python
for col in ["channel", "priority", "is_premium"]:
    print(col, raw[col].nunique())
    print(raw[col].value_counts(dropna=False).head(20))
```
- Prints how many spellings each column has, then the 20 most common.

### INSP-4 · Memory use per column
`@inspect` `fn:memory_usage` `arg:deep` — ram size bytes
```python
df.memory_usage(deep=True).sort_values(ascending=False)
```
- `deep=True` counts the real size of strings, not only the pointers.

---

## 3. Types `@types`

### TYPE-1 · Python type traps
`@types` `fn:bool` `fn:int` `fn:round` `fn:isclose` `err:invalid-literal` `!trap` — truthy float precision banker's rounding nan equality
```python
bool("False")                  # True  (non-empty string is truthy)
int("45.0")                    # ValueError: invalid literal for int()
int(float("45.0"))             # 45
0.1 + 0.2 == 0.3               # False → math.isclose(0.1 + 0.2, 0.3)
float("nan") == float("nan")   # False → math.isnan(x) / pd.isna(x)
round(2.5), round(3.5)         # (2, 4)  halves go to the even number
"45" + "1"                     # "451"
```
- Money as float collects rounding errors. Use integer cents or `decimal.Decimal` when exact values matter.

### TYPE-2 · pandas dtypes and their missing markers
`@types` `fn:astype` `fn:dtypes` — int64 Int64 boolean str category object datetime nullable
| dtype | Missing marker | Note |
|---|---|---|
| `int64` | can't hold missing | one NaN turns the column into `float64` |
| `Int64` | `pd.NA` | nullable integer |
| `float64` | `NaN` | |
| `bool` | can't hold missing | |
| `boolean` | `pd.NA` | nullable boolean |
| `str` | `NaN` | default text dtype in pandas 3 |
| `category` | `NaN` | fixed label set; can be ordered |
| `datetime64[us]` / `datetime64[us, UTC]` | `NaT` | naive / timezone-aware |
| `object` | anything | warning sign: mixed types |

### TYPE-3 · Keep integers with gaps
`@types` `fn:astype` `fn:to_numeric` `err:cannot-safely-cast` `!trap` — Int64 nullable integer missing upcast float
```python
age = pd.to_numeric(s, errors="coerce").astype("Int64")
```
- `[18, None, 40]` becomes `18, <NA>, 40` instead of `18.0, NaN, 40.0`.
- `45.0` is accepted. `4.5` raises `TypeError: cannot safely cast non-equivalent …`, which tells you the column isn't really integer.

### TYPE-4 · Test for missing (None, NaN, pd.NA, NaT)
`@types` `fn:isna` `fn:notna` `!trap` — null none nan na nat compare equals np.nan
```python
s.isna()       # True for None, NaN, pd.NA, NaT
pd.isna(x)     # same, for one value
```
- `s == np.nan` is always False. Never use it.

---

## 4. Select and filter `@select`

### SEL-1 · Select columns and rows
`@select` `fn:loc` `fn:iloc` — column row subset label position
```python
df["text"]                       # one column → Series
df[["text", "intent"]]           # several columns → DataFrame (double brackets)
df[mask]                         # rows where mask is True
df.loc[mask, ["text"]]           # rows by condition + columns by label
df.iloc[0:5, 0:2]                # by position
```

### SEL-2 · Update some rows of a column
`@select` `fn:loc` — assign set value conditional update
```python
df.loc[df["age"] > 100, "age"] = pd.NA
```
- The one correct way to change part of a column. See COW-1 for what doesn't work.

### SEL-3 · Combine conditions (masks)
`@select` `fn:isin` `fn:between` `err:ambiguous` `!trap` — and or not filter boolean mask parentheses
```python
m = (df["channel"].isin(["email", "web"])) & (df["text"].str.contains("refund", case=False))
m_or  = (df["channel"] == "email") | (df["channel"] == "web")
m_not = ~df["text"].str.contains("refund")
m_rng = df["age"].between(13, 100)        # inclusive on both ends
```
- `&` and, `|` or, `~` not. Put parentheses around every condition, because `&` binds before `==`.
- `and`/`or`/`not` on a Series raise `ValueError: The truth value of a Series is ambiguous`.

### SEL-4 · Filter with a query string
`@select` `fn:query` — filter expression string condition
```python
df.query("channel != '' and age >= 18")
```
- Inside `query()`, `and`/`or` are allowed (it's a mini-language, not Python on Series).

---

## 5. String methods `@str`

### STR-1 · Normalize a text column
`@str` `fn:str.strip` `fn:str.lower` `fn:str.casefold` `fn:str.replace` `fn:str.split` `fn:str.join` — whitespace lowercase trim collapse spaces
```python
s.str.strip()                              # "  Email " → "Email"
s.str.lower()                              # "Email" → "email"
s.str.casefold()                           # "Straße" → "strasse" (for matching)
s.str.replace(r"\s+", " ", regex=True)     # "a   b" → "a b"
s.str.split().str.join(" ")                # collapse every whitespace run, trims ends too
```

### STR-2 · Test, extract, measure
`@str` `fn:str.contains` `fn:str.fullmatch` `fn:str.extract` `fn:str.len` `fn:str.startswith` `fn:str.isupper` `arg:case` `arg:expand` — regex match find substring length
```python
s.str.contains("refund", case=False)       # True/False per row
s.str.fullmatch(r"\d+")                    # whole string must match
s.str.extract(r"#(\d+)", expand=False)     # "order #123" → "123" (Series)
s.str.len()                                # length
s.str.startswith("bdt")
s.str.isupper()                            # ALL CAPS rows
```
- `str.extract` returns a DataFrame unless `expand=False` (one group → Series).

### STR-3 · Remove invisible characters
`@str` `@text` `fn:str.translate` — zero-width space bom non-breaking space nbsp
```python
s.str.translate({0x200B: None, 0xFEFF: None, 0x00A0: " "})
```
- Deletes zero-width spaces and BOMs, turns non-breaking spaces into normal spaces.

---

## 6. New columns `@col`

### COL-1 · Vectorized vs map vs apply
`@col` `fn:map` `fn:apply` — speed loop slow fast vectorized
```python
df["len"] = df["text"].str.len()                    # vectorized: fast
df["ch"]  = df["ch_raw"].map({"e": "email"})        # dict lookup: fast; keys not in dict → NaN
df["x"]   = df["text"].apply(my_func)               # Python call per row: slow
```
- Use `apply` only when no vectorized method exists, and make `my_func` a named, tested function.

### COL-2 · Method chaining with `assign`
`@col` `fn:assign` `fn:query` `fn:reset_index` `arg:drop` — pipeline chain lambda readable
```python
clean = (
    raw
    .assign(channel=lambda d: d["channel"].str.strip().str.lower())
    .query("channel != ''")
    .reset_index(drop=True)
)
```
- `assign` adds or replaces a column. `lambda d` is the DataFrame at that point in the chain.
- `reset_index(drop=True)` renumbers rows 0…n−1 and throws away the old index.

---

## 7. Copy-on-Write `@cow`

### COW-1 · What changes `df` in pandas 3
`@cow` `fn:loc` `err:chained-assignment` `!trap` — SettingWithCopyWarning copy view pandas 3
```python
sub = df[df.a > 1]; sub["b"] = 0     # changes sub only; df untouched
df["b"][df.a > 1] = 0                # changes NOTHING in df (ChainedAssignmentError warning)
df.loc[df.a > 1, "b"] = 0            # correct
```
- Every selection behaves like a new copy. `SettingWithCopyWarning` no longer exists; extra `.copy()` calls are only for old pandas.

---

## 8. Group `@group`

### GRP-1 · `agg` (one row per group) vs `transform` (one row per original row)
`@group` `fn:groupby` `fn:agg` `fn:transform` — summary per group broadcast back to rows
```python
df.groupby("customer_id")["ticket_id"].agg("count")        # C1: 2, C2: 1
df.groupby("customer_id")["ticket_id"].transform("count")  # 2, 2, 1  (aligned with df)
```
- `agg` → summary table indexed by group. `transform` → same length and index as `df`, so you can filter or add a column.

### GRP-2 · Filter rows by a group property
`@group` `fn:transform` — customers with at least n rows group filter
```python
n = df.groupby("customer_id")["ticket_id"].transform("size")
df[n >= 10]
```
- `size` counts rows (NaN included). `count` skips NaN.

### GRP-3 · Most common value per group, on every row
`@group` `fn:transform` `fn:value_counts` — mode majority per group
```python
df["main_channel"] = (
    df.groupby("customer_id")["channel_n"].transform(lambda x: x.value_counts().index[0])
)
```
- `value_counts()` sorts by frequency, so `.index[0]` is the most common value. Ties are broken by order, which isn't a rule you control.

### GRP-4 · Several aggregations at once
`@group` `fn:agg` `fn:nunique` — named aggregation multiple stats summary table
```python
df.groupby("channel").agg(
    tickets=("ticket_id", "count"),
    customers=("customer_id", "nunique"),
    median_amount=("order_amount", "median"),
)
```
- Each argument is `new_column=(source_column, function)`.

---

## 9. Merge and concat `@merge`

### MRG-1 · Safe left join
`@merge` `fn:merge` `arg:how` `arg:validate` `arg:indicator` `err:merge-keys-not-unique` `!trap` — join lookup table rows multiply duplicate keys
```python
merged = tickets.merge(customers, on="customer_id", how="left",
                       validate="many_to_one", indicator=True)
merged["_merge"].value_counts()     # both / left_only / right_only
```
- `validate="many_to_one"` raises `MergeError: Merge keys are not unique in right dataset` instead of silently multiplying rows.
- `indicator=True` adds `_merge`, so you can count tickets with no customer (`left_only`).
- `how`: `inner` = keys in both, `left` = all left rows, `outer` = everything.

### MRG-2 · Stack DataFrames
`@merge` `fn:concat` `arg:ignore_index` — append union rows stack
```python
pd.concat([df1, df2], ignore_index=True)
```
- Check the columns match first. Mismatched names create NaN-filled extra columns.

---

## 10. Reshape `@reshape`

### RSH-1 · Long → wide summary
`@reshape` `fn:pivot_table` `arg:aggfunc` — crosstab cross table counts by two columns
```python
df.pivot_table(index="channel", columns="priority", values="ticket_id", aggfunc="count")
```

### RSH-2 · Wide → long
`@reshape` `fn:melt` `arg:id_vars` — unpivot metrics columns to rows
```python
df.melt(id_vars=["ticket_id"], value_vars=["score_a", "score_b"],
        var_name="metric", value_name="value")
```

---

## 11. Categories `@cat`

### CAT-1 · Clean a category column
`@cat` `fn:str.strip` `fn:str.lower` `fn:map` — normalize variants allowed values channel
```python
CHANNELS = {"email": "email", "chat": "chat", "phone": "phone", "web": "web"}
channel = raw["channel"].str.strip().str.lower().map(CHANNELS)
```
- strip → lower → map. Anything not in the dict (`"unknown"`, `""`, new spellings) becomes NaN, so unknown values can't sneak through.
- Whether `"unknown"` is missing or a real category is a decision. Write it down.

### CAT-2 · Ordered category
`@cat` `fn:CategoricalDtype` `fn:astype` `arg:ordered` — priority low medium high sort compare
```python
PRIO = pd.CategoricalDtype(["low", "medium", "high"], ordered=True)
prio = s.map(PRIO_MAP).astype(PRIO)
prio > "low"            # works
prio.sort_values()      # low, medium, high
```
- Values outside the list become NaN. Ambiguous codes (`"1"`: high or low?) should map to missing, not a guess.

### CAT-3 · Category dtype to save memory
`@cat` `@prod` `fn:astype` — memory repeated strings small
```python
df["intent"] = df["intent"].astype("category")
```

---

## 12. Booleans `@bool`

### BOOL-1 · Parse yes/no strings into nullable boolean
`@bool` `fn:map` `fn:astype` `!trap` — yes no true false y n 1 0 maybe
```python
YES_NO = {"yes": True, "y": True, "true": True, "1": True,
          "no": False, "n": False, "false": False, "0": False}
is_premium = raw["is_premium"].str.strip().str.lower().map(YES_NO).astype("boolean")
```
- Both sides are mapped explicitly. `"maybe"` and `""` become `<NA>`, not False.
- Trap: `raw["is_premium"].astype(bool)` makes every non-empty string True, including `"no"` and `"0"`.

---

## 13. Numbers and money `@num`

### NUM-1 · Parse to numbers and count what was coerced
`@num` `fn:to_numeric` `arg:errors` `!trap` — convert cast string to number coerce nan
```python
num = pd.to_numeric(cleaned, errors="coerce")
n_coerced = num.isna().sum() - originally_missing
```
- `errors="coerce"`: unparseable → NaN instead of raising.
- Line 2: always report how many values coerce destroyed. Fail or alert above a threshold.

### NUM-2 · Parse messy money strings
`@num` `fn:mask` `fn:str.replace` `fn:to_numeric` `!trap` — currency $ BDT thousands separator decimal comma price amount
```python
t = raw["order_amount"].str.strip().str.lower()
t = t.mask(t.isin(["", "n/a", "null", "-", "none"]))                  # 1 missing markers → NaN
t = t.str.replace(r"^(\$|bdt)\s*", "", regex=True)                   # 2 strip currency
t = t.str.replace(r"^(-?\d+),(\d{1,2})$", r"\1.\2", regex=True)      # 3 decimal comma: "12,5" → "12.5"
t = t.str.replace(",", "", regex=False)                              # 4 thousands: "1,200.50" → "1200.50"
amount = pd.to_numeric(t, errors="coerce")                           # 5 "thirty" → NaN
```
- Step 3 must run before step 4, otherwise `"12,5"` becomes `125`.
- `-50` and `999999` parse fine. Whether they're valid is a domain question (OUT-1).
- `$` and `BDT` amounts can't be compared. Keep a `currency` column and convert, or keep one currency and mark the rest missing.

### NUM-3 · Flag sentinels and negatives
`@num` `@outlier` `fn:eq` `fn:lt` — 999999 placeholder unknown stored as number refund
```python
is_sentinel = amount.eq(999999)
is_negative = amount.lt(0)
amount_clean = amount.mask(is_sentinel | is_negative)
```
- `mask(cond)` sets values to NaN where `cond` is True. Keep the flags if they carry signal.

---

## 14. Dates and timezones `@date`

### DATE-1 · Pick rows that match one date pattern
`@date` `fn:str.fullmatch` — detect format regex mixed formats
```python
s = raw["created_at"].str.strip()
iso_naive  = s.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
iso_offset = s.str.fullmatch(r"\d{4}-\d{2}-\d{2}T.*[+-]\d{2}:\d{2}")
day_first  = s.str.fullmatch(r"\d{2}/\d{2}/\d{4}")
month_name = s.str.fullmatch(r"[A-Z][a-z]{2} \d{1,2}, \d{4}")
epoch      = s.str.fullmatch(r"\d{9,10}")
```
- One boolean mask per pattern. Check that every non-blank row matches exactly one.

### DATE-2 · Parse one pattern with an explicit format
`@date` `fn:to_datetime` `arg:format` `arg:errors` `arg:unit` `arg:utc` `!trap` — strptime %d/%m/%Y day first month name epoch unix
```python
pd.to_datetime(s[iso_naive],  format="%Y-%m-%d %H:%M:%S", errors="coerce")
pd.to_datetime(s[iso_offset], format="ISO8601", utc=True)
pd.to_datetime(s[day_first],  format="%d/%m/%Y",  errors="coerce")
pd.to_datetime(s[month_name], format="%b %d, %Y", errors="coerce")
pd.to_datetime(s[epoch].astype("int64"), unit="s", utc=True)
```
- One exact format per pattern. `errors="coerce"` turns impossible dates (`2026-02-30`) into `NaT`. Count them.
- Never `format="mixed"` on ambiguous data: `05/03/2026` can be read as either day or month first.

### DATE-3 · Naive local time → UTC
`@date` `fn:dt.tz_localize` `fn:dt.tz_convert` — timezone Asia/Dhaka store utc display local
```python
parsed.dt.tz_localize("Asia/Dhaka").dt.tz_convert("UTC")
```
- `tz_localize`: "these naive times are Dhaka time". `tz_convert`: move to UTC. Store UTC, display local.

### DATE-4 · Combine all patterns into one UTC column
`@date` `fn:loc` `fn:to_datetime` — merge patterns single datetime column
```python
out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[us, UTC]")
out.loc[iso_naive] = (pd.to_datetime(s[iso_naive], format="%Y-%m-%d %H:%M:%S", errors="coerce")
                        .dt.tz_localize("Asia/Dhaka").dt.tz_convert("UTC"))
out.loc[epoch] = pd.to_datetime(s[epoch].astype("int64"), unit="s", utc=True)
# … same for the other patterns
```
- Start with an all-`NaT` UTC column, then fill each pattern's rows. Rows matching no pattern stay `NaT`.
- Sanity check: `out.min()` and `out.max()` must fall inside the export period.

### DATE-5 · "Mixed timezones detected"
`@date` `fn:to_datetime` `err:mixed-timezones` `!trap` — naive aware together utc=True
```python
pd.to_datetime(pd.Series(["2026-03-05 14:22:00", "2026-03-05T14:22:00+06:00"]), format="ISO8601")
# ValueError: Mixed timezones detected. Pass utc=True …
```
- pandas refuses to mix naive and aware values. Don't silence it with `utc=True` unless the naive times really are UTC. Split by pattern and localize the naive rows (DATE-3).

### DATE-6 · Compare a UTC column with a date
`@date` `fn:Timestamp` `err:invalid-comparison` `!trap` — filter date range cutoff tz-aware naive
```python
cut = pd.Timestamp("2026-09-01", tz="UTC")
train = df[df["created_at"] < cut]
```
- Comparing a UTC column with a naive `pd.Timestamp("2026-09-01")` raises `TypeError: Invalid comparison between dtype=datetime64[us, UTC] and Timestamp`. Give the cutoff a timezone.

---

## 15. Missing values `@missing`

### MISS-1 · Drop, fill, flag
`@missing` `fn:dropna` `fn:fillna` `fn:isna` `arg:subset` — remove rows impute constant indicator
```python
df = df.dropna(subset=["text", "intent"])          # rows unusable for training
df["channel"] = df["channel"].fillna("unknown")    # absence as its own category
df["age_missing"] = df["age"].isna()               # missing indicator (MNAR / unsure)
```
- Count what you drop. Median/mode filling learns from data, so it goes in a Pipeline (FEAT-4), fitted on train only.

### MISS-2 · Which kind of missing?
`@missing` — MCAR MAR MNAR missingness type decide
| Type | Depends on | Do |
|---|---|---|
| MCAR | nothing | dropping is unbiased (loses data) |
| MAR | other observed columns | impute using them (train only) |
| MNAR | the missing value itself | add a missing-indicator column |

---

## 16. Duplicates and label conflicts `@dup`

### DUP-1 · Exact duplicate rows
`@dup` `fn:duplicated` `fn:drop_duplicates` — whole row exported twice
```python
df.duplicated().sum()
df = df.drop_duplicates().reset_index(drop=True)
```
- `keep="first"` (default) depends on row order. Sort first if you need it reproducible.

### DUP-2 · ID collisions (same key, different content)
`@dup` `@quarantine` `fn:duplicated` `arg:keep` `arg:subset` — ticket_id collision same id different rows
```python
collide = df.duplicated(subset="ticket_id", keep=False)
quarantine = df[collide]; df = df[~collide]
```
- `keep=False` marks every copy, not just the later ones. Quarantine both rows: keeping "the first" is arbitrary.

### DUP-3 · Duplicates after normalization
`@dup` `fn:str.lower` `fn:str.split` `fn:drop_duplicates` — normalized key near duplicate spaces case
```python
df["text_n"] = df["text"].str.lower().str.split().str.join(" ")
df = df.drop_duplicates(subset="text_n")
```
- Dedup on a normalized key column; keep the original text column for the model.

### DUP-4 · Same text, different labels: three policies
`@dup` `fn:groupby` `fn:transform` `fn:nunique` `fn:value_counts` — conflicting labels majority vote threshold 80%
```python
g = df.groupby("text_n")["intent_n"]
n_labels = g.transform("nunique")
majority = g.transform(lambda x: x.value_counts().index[0])
share    = g.transform(lambda x: x.value_counts(normalize=True).iloc[0])

drop_all  = n_labels == 1                                # policy A: drop every conflicting text
keep_vote = df["intent_n"] == majority                   # policy B: majority vote
keep_80   = (share >= 0.8) & (df["intent_n"] == majority)  # policy C: majority only if ≥ 80%
```
- Each policy is a "keep" mask. Report `(~mask).sum()` rows dropped for each.
- `share` is the majority label's fraction of that text's copies. 0.8 is your chosen, written-down threshold.

---

## 17. Outliers and invalid values `@outlier`

### OUT-1 · Domain rule first
`@outlier` `fn:between` `fn:mask` — impossible values valid range age
```python
age = age.mask(~age.between(13, 100))
```
- Age 250 is impossible, not an outlier. Statistics are for possible-but-unusual values.

### OUT-2 · IQR fences
`@outlier` `fn:quantile` `fn:between` `!trap` — interquartile range 1.5 fence flag
```python
q1, q3 = x.quantile([0.25, 0.75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
outside = ~x.between(lo, hi) & x.notna()
```
- `between` returns False for NaN, so `~between` would count NaN as outliers. The `& x.notna()` fixes that.
- Remove sentinels and impossible values before computing the fences.

### OUT-3 · z-score, clip, log
`@outlier` `fn:clip` `fn:log1p` `fn:std` — standard score cap winsorize skewed money
```python
z = (x - x.mean()) / x.std()                  # assumes a roughly normal shape; bad for money
x_cap = x.clip(upper=x.quantile(0.99))        # cap at the 99th percentile
x_log = np.log1p(x)                           # ln(1 + x) for right-skewed, non-negative data
```
- For valid-but-extreme values prefer flag, clip or log over deleting.

---

## 18. Quarantine and reports `@quarantine`

### QUA-1 · Split bad rows off with a reason
`@quarantine` `fn:select` `fn:value_counts` — reject rows reason report counts row accounting
```python
rules = {
    "id collision":   df.duplicated("ticket_id", keep=False),
    "empty text":     df["text"].isna() | df["text"].str.strip().eq(""),
    "missing intent": df["intent"].isna(),
}
reason = pd.Series(np.select(list(rules.values()), list(rules.keys()), default=""), index=df.index)
quarantine = df[reason != ""].assign(reason=reason)
clean = df[reason == ""]
report = reason[reason != ""].value_counts().to_dict()
assert len(clean) + len(quarantine) == len(df)
```
- `np.select` gives each row the first rule that matches (dict order = priority).
- `isna() |` is needed because `.str.strip().eq("")` returns False for NaN. `np.select` needs plain bool masks (no `<NA>`): wrap nullable masks in `.fillna(False)`.
- The `assert` is the row accounting: input = clean + quarantine.

---

## 19. Text cleaning `@text`

### TXT-1 · Fix mojibake (run first)
`@text` `fn:fix_text` — encoding broken characters Ã â€™ ftfy
```python
import ftfy
fixed = raw["text"].map(ftfy.fix_text)
```
- `cafÃ©` → `café`, `donâ€™t` → `don't`. Every later step matches characters, so this runs before all of them.

### TXT-2 · Unicode normalization
`@text` `fn:normalize` — NFC NFKC compatibility full-width ligature
```python
import unicodedata
unicodedata.normalize("NFKC", "ﬁle ① Ｈｅｌｌｏ")    # 'file 1 Hello'
unicodedata.normalize("NFC", s)                      # safe default (Bangla too)
```
- NFKC for TF-IDF features. NFC (or nothing) for transformer input; the tokenizer normalizes itself.

### TXT-3 · Strip HTML
`@text` `fn:BeautifulSoup` `fn:get_text` `fn:unescape` — tags entities &amp; markup
```python
s.str.replace(r"<[^>]+>", " ", regex=True)                       # simple tags
BeautifulSoup(text, "html.parser").get_text(" ")                  # real HTML; also decodes &amp;
html.unescape(text)                                               # leftover entities only
```
- Replace tags with a space so words don't stick together.

### TXT-4 · Mask PII and IDs with placeholder tokens
`@text` `@regex` `fn:compile` `fn:str.replace` `!trap` — url email phone order id privacy placeholder
```python
URL   = re.compile(r"https?://\S+")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"\+?880\s?1\d{9}")
ORDER = re.compile(r"#\d+")
s = (s.str.replace(URL, "<URL>", regex=True)
      .str.replace(EMAIL, "<EMAIL>", regex=True)
      .str.replace(PHONE, "<PHONE>", regex=True)
      .str.replace(ORDER, "<ORDER_ID>", regex=True))
```
- Order matters: URL before email (URLs can contain `@`), both before phone (digit runs).
- Masking keeps the signal ("there was an email here") and removes personal data.

### TXT-5 · Keep placeholders safe (idempotency)
`@text` `@regex` `fn:compile` `!trap` — clean twice lowercase placeholder html strip removes <URL>
```python
PH  = re.compile(r"(<(?:URL|EMAIL|PHONE|ORDER_ID)>)")
TAG = re.compile(r"<(?!(?:URL|EMAIL|PHONE|ORDER_ID)>)[^>]+>")
def lower_keep_ph(t: str) -> str:
    return "".join(p if PH.fullmatch(p) else p.lower() for p in PH.split(t))
```
- `TAG` is the HTML-tag regex that skips your placeholders (negative lookahead `(?!…)`), so a second cleaning pass doesn't delete `<URL>`.
- `lower_keep_ph` splits around placeholders and lowercases only the other pieces.
- Test it: `clean(clean(x)) == clean(x)`.

### TXT-6 · Measure noise patterns
`@text` `fn:str.contains` `fn:str.isupper` — count rows html url emoji mojibake bangla all caps
```python
checks = {
    "html": r"<[^>]+>", "url": r"https?://\S+", "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "phone": r"\+?880\s?1\d{9}", "mojibake": r"Ã", "bangla": r"[\u0980-\u09FF]",
    "emoji": r"[\U0001F300-\U0001FAFF]",
}
{name: s.str.contains(p, regex=True).sum() for name, p in checks.items()} | {"caps": s.str.isupper().sum()}
```
- One count per pattern. Then look at 3 examples of each before writing rules.

### TXT-7 · Bangla and Banglish
`@text` `!trap` — bengali script unicode block non-ascii banglish
```python
has_bangla = s.str.contains(r"[\u0980-\u09FF]")
```
- Bangla script is U+0980–U+09FF. Normalize with NFC. `.lower()` does nothing to it.
- Banglish (`amar order kothay`) is Latin script; a regex can't detect it.
- Never strip "non-ASCII" characters: it deletes all Bangla.

### TXT-8 · How much to clean, by model
`@text` `@tfidf` `@hf` — tfidf vs transformer bert lowercase stopwords
| Step | TF-IDF | Transformer |
|---|---|---|
| mojibake, HTML, PII masks, whitespace | ✅ | ✅ |
| lowercase | ✅ | ❌ for cased models |
| NFKC | ✅ | ⚠️ leave to the tokenizer |
| remove punctuation / stopwords, stem | sometimes | ❌ |

---

## 20. Regex `@regex`

### RGX-1 · The patterns you'll use
`@regex` — syntax cheat \s \d \w \b lazy greedy group anchor
| Pattern | Meaning |
|---|---|
| `\s+` | one or more whitespace |
| `\d`, `\d{4}` | a digit, exactly 4 digits |
| `\w` | letter/digit/`_` (Unicode-aware) |
| `[^a-z]` | anything except a–z |
| `^` `$` | start, end (`fullmatch` = `^…$`) |
| `(…)` | capture group |
| `(?:…)` | group without capturing |
| `(?!…)` | negative lookahead ("not followed by") |
| `.*?` | lazy: as few as possible (`<.*?>` stops at the first `>`) |
| `\b` | word boundary (`\border\b` ≠ `ordered`) |

### RGX-2 · Use regex in Python and pandas
`@regex` `fn:compile` `fn:sub` `fn:str.replace` `fn:str.contains` `fn:str.extract` `!trap` — raw string re module
```python
PAT = re.compile(r"#(\d+)")            # compile once, reuse
PAT.sub("<ORDER_ID>", text)            # plain Python
s.str.replace(PAT, "<ORDER_ID>", regex=True)
```
- Always write `r"..."`. Without `r`, `"\b"` is a backspace character.

### RGX-3 · Drill patterns (Bangladesh data)
`@regex` — phone mobile 01 +880 order price date dd/mm/yyyy
| Target | Pattern |
|---|---|
| BD mobile (`01XXXXXXXXX`, optional `+880`) | `(?:\+?880\s?)?0?1\d{9}` |
| order ID `#12345` | `#\d+` |
| price `$12.50` / `BDT 1,200` / `BDT1200` | `(?:\$\|BDT\s?)(?:\d{1,3}(?:,\d{3})+\|\d+)(?:\.\d{1,2})?` |
| date `dd/mm/yyyy` | `\d{2}/\d{2}/\d{4}` |
- Spoiler for Ex 3.5: write your own first, then compare.
- In the table, `\|` is a plain `|` (escaped only because of the table).
- The date pattern checks shape only (`13/13/2026` matches). `to_datetime(..., errors="coerce")` catches impossible dates.

---

## 21. Classic text features `@tfidf`

### TFIDF-1 · Tokenization differences
`@tfidf` `fn:CountVectorizer` `arg:token_pattern` `!trap` — single character tokens dropped default token pattern
```python
CountVectorizer().build_analyzer()("I need a refund 4 order 5")
# ['need', 'refund', 'order']
CountVectorizer(token_pattern=r"(?u)\b\w+\b").build_analyzer()("I need a refund 4 order 5")
# ['i', 'need', 'a', 'refund', '4', 'order', '5']
```
- The default keeps only tokens of 2+ characters. Change it when single characters matter ("size 9").
- `build_analyzer()` shows exactly what the vectorizer will see. Use it to debug.

### TFIDF-2 · TF-IDF vectorizer and its settings
`@tfidf` `fn:TfidfVectorizer` `arg:ngram_range` `arg:min_df` `arg:max_df` `arg:max_features` `arg:sublinear_tf` `arg:analyzer` — bigrams char ngrams typos vocabulary
```python
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9,
                      max_features=50_000, sublinear_tf=True)
X_train = vec.fit_transform(train_texts)    # learn vocabulary + idf from train
X_test  = vec.transform(test_texts)         # reuse them
TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))   # char n-grams inside word boundaries
```
- `min_df=2`: drop terms in < 2 docs. `max_df=0.9`: drop terms in > 90% of docs. `sublinear_tf`: 1 + log(tf).
- `char_wb` is robust to typos and Banglish spelling variants. Costs many more features.

### TFIDF-3 · TF-IDF formula (scikit-learn defaults)
`@tfidf` `fn:TfidfVectorizer` `fn:idf_` — formula smooth idf l2 norm worked example
```
idf(t) = ln((1 + n) / (1 + df(t))) + 1
tfidf(t, d) = count(t, d) × idf(t), then each row is L2-normalized
```
- Corpus `cancel my order` · `track my order` · `refund my money`: idf(cancel) = 1.6931, idf(order) = 1.2877, idf(my) = 1.0000.
- Row 0 after L2: cancel 0.7203, my 0.4254, order 0.5478 (verified with scikit-learn 1.9.1).

### TFIDF-4 · Inspect a fitted vectorizer
`@tfidf` `fn:get_feature_names_out` `fn:vocabulary_` `fn:idf_` — vocab size features list
```python
vec.get_feature_names_out()    # array of terms, column order
len(vec.vocabulary_)           # vocabulary size
vec.idf_                       # idf per column
```

### TFIDF-5 · Custom preprocessor ignores `lowercase`
`@tfidf` `fn:TfidfVectorizer` `arg:preprocessor` `arg:lowercase` `!trap` — custom cleaner case not lowered
```python
TfidfVectorizer(preprocessor=clean_for_tfidf)   # lowercase=True is now ignored
```
- Passing `preprocessor` replaces the built-in lowercase step. Lowercase inside your own cleaner.

### TFIDF-6 · Sparse matrices
`@tfidf` `fn:nnz` `fn:toarray` `!trap` — csr memory density dense
```python
X.nnz                                   # stored non-zero values
X.nnz / (X.shape[0] * X.shape[1])       # density
X[:3].toarray()                         # only a few rows, for inspection
```
- Never `.toarray()` the full matrix: 26k × 50k as float64 is ~10 GB.

### TFIDF-7 · Hashing instead of a vocabulary
`@tfidf` `fn:HashingVectorizer` `fn:TfidfTransformer` `arg:n_features` — streaming no fit huge data
```python
hv = make_pipeline(HashingVectorizer(n_features=2**20, alternate_sign=False), TfidfTransformer())
```
- Fixed memory, works on streams. You can't map columns back to words, and collisions merge words.

### TFIDF-8 · Explain one prediction
`@tfidf` `fn:coef_` `fn:argsort` — top features why predicted interpret coefficients
```python
x = vec.transform([text])
k = list(clf.classes_).index(clf.predict(x)[0])
contrib = x.toarray()[0] * clf.coef_[k]
top = np.argsort(contrib)[::-1][:5]
list(zip(vec.get_feature_names_out()[top], contrib[top].round(3)))
```
- Contribution = tfidf value × that class's coefficient. The 5 largest drove the prediction.
- One row → `.toarray()` is safe here.

### TFIDF-9 · Label ↔ id maps
`@tfidf` `@hf` `fn:sorted` `!trap` — label2id id2label LabelEncoder target
```python
labels = sorted(y.unique())
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for l, i in label2id.items()}
```
- Build once from a sorted list and save with the model.
- `LabelEncoder` is for targets only. On features it invents an order (`chat < email < web`).

---

## 22. Structured features `@feat`

### FEAT-1 · Scalers
`@feat` `fn:StandardScaler` `fn:MinMaxScaler` `fn:RobustScaler` `!trap` — standardize normalize ddof population std
```python
StandardScaler()   # (x − mean) / std   ← std uses ddof=0
MinMaxScaler()     # (x − min) / (max − min), sensitive to outliers
RobustScaler()     # (x − median) / IQR
```
- For x = [1, 2, 3, 4]: `StandardScaler().scale_` = 1.1180, but `np.std(x, ddof=1)` = 1.2910.
- Tree models don't need scaling.

### FEAT-2 · Log and binning transformers
`@feat` `fn:FunctionTransformer` `fn:KBinsDiscretizer` `fn:log1p` — skew buckets
```python
FunctionTransformer(np.log1p)
KBinsDiscretizer(n_bins=5, encode="onehot", strategy="quantile")
```

### FEAT-3 · Categorical encoders
`@feat` `fn:OneHotEncoder` `fn:OrdinalEncoder` `fn:TargetEncoder` `arg:handle_unknown` `arg:min_frequency` `arg:categories` `err:unknown-categories` `!trap` — one-hot unseen category production rare grouping
```python
OneHotEncoder(handle_unknown="ignore")                     # unseen category → all zeros
OneHotEncoder(handle_unknown="ignore", min_frequency=20)   # rare categories grouped
OrdinalEncoder(categories=[["low", "medium", "high"]])     # explicit order
TargetEncoder()                                            # cross-fits inside fit_transform
```
- Without `handle_unknown="ignore"`, a new value (`"whatsapp"`) raises `Found unknown categories` at inference.
- Ordinal only for truly ordered values. Naive target encoding leaks the target.

### FEAT-4 · Impute with a missing indicator
`@feat` `@missing` `fn:SimpleImputer` `arg:strategy` `arg:add_indicator` — median fill was missing column
```python
SimpleImputer(strategy="median", add_indicator=True)
```
- Fills NaN with the train median and adds a 0/1 "was missing" column. Put it inside the Pipeline.

### FEAT-5 · Datetime features (local time)
`@feat` `@date` `fn:dt.tz_convert` `fn:dt.hour` `fn:dt.dayofweek` `fn:sin` `fn:cos` — hour weekday weekend cyclical encoding Bangladesh
```python
local = df["created_at"].dt.tz_convert("Asia/Dhaka")
df["hour"] = local.dt.hour
df["dow"] = local.dt.dayofweek                       # Mon=0 … Sun=6
df["is_weekend"] = df["dow"].isin([4, 5])            # Fri, Sat in Bangladesh
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
```
- Convert UTC to local before extracting. sin/cos puts 23:00 next to 00:00.

### FEAT-6 · ColumnTransformer + Pipeline
`@feat` `@split` `fn:ColumnTransformer` `fn:Pipeline` `fn:make_pipeline` `!trap` — mixed text numeric categorical one object
```python
pre = ColumnTransformer([
    ("text", TfidfVectorizer(min_df=2), "text"),                     # string, not ["text"]
    ("cat",  OneHotEncoder(handle_unknown="ignore"), ["channel", "region"]),
    ("num",  make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                           StandardScaler()), ["order_amount"]),
])
pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
pipe.fit(X_train, y_train)
```
- Each tuple: (name, transformer, columns). Text gets a single column name as a string, because the vectorizer needs 1-D input.
- Columns not listed are dropped (`remainder="drop"` default).
- Reach inside: `pipe.named_steps["pre"].named_transformers_["text"]`.

---

## 23. Splits, leakage, pipelines `@split`

### SPL-1 · Stratified random split
`@split` `fn:train_test_split` `arg:stratify` `arg:random_state` — train test 80/20 imbalanced
```python
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
```

### SPL-2 · Group split (no customer in both sets)
`@split` `fn:GroupShuffleSplit` `fn:StratifiedGroupKFold` `arg:groups` — customer leakage group kfold
```python
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(gss.split(X, y, groups=df["customer_id"]))
assert not set(df["customer_id"].iloc[tr_idx]) & set(df["customer_id"].iloc[te_idx])
```
- `split` yields index arrays; `next(...)` takes the first (only) split. The assert is your no-overlap test.

### SPL-3 · Time split
`@split` `@date` `fn:sort_values` `fn:TimeSeriesSplit` — temporal leakage future train past
```python
df = df.sort_values("created_at")
cut = pd.Timestamp("2026-09-01", tz="UTC")
train, test = df[df["created_at"] < cut], df[df["created_at"] >= cut]
```
- For CV on time-ordered data: `TimeSeriesSplit(n_splits=5)`.

### SPL-4 · Measure duplicate leakage (text overlap)
`@split` `@dup` `fn:isin` `!trap` — test texts seen in train memorization overlap percent
```python
overlap = test["text_n"].isin(set(train["text_n"])).mean()
print(f"{overlap:.1%} of test texts appear verbatim in train")
```
- Report this number next to the score. Dedup before the split makes it 0%.

### SPL-5 · Cross-validation of a whole pipeline
`@split` `fn:cross_val_score` `fn:StratifiedKFold` `arg:scoring` — cv folds macro f1 no preprocessing leakage
```python
cv = StratifiedKFold(5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
```
- The whole pipeline (vectorizer included) is re-fitted on each fold's training part.

### SPL-6 · What goes before vs inside the Pipeline
`@split` — leakage order preprocessing before after split fit
| Step | Where |
|---|---|
| parse, normalize, map, mask, dedup, drop invalid | before the split (plain functions) |
| imputer, scaler, vectorizer, encoder | inside the Pipeline (learn from train only) |
| oversampling | inside CV, train folds only |

### SPL-7 · Stateless custom step
`@split` `fn:FunctionTransformer` `err:pickle-lambda` `!trap` — wrap function in pipeline joblib lambda
```python
def clean_series(X): return pd.Series(X).map(clean_text_v2)   # module-level, named
FunctionTransformer(clean_series)
```
- A `lambda` here can't be saved with `joblib.dump` (pickle error). Use a module-level function.

### SPL-8 · Stateful custom transformer (template)
`@split` `fn:BaseEstimator` `fn:TransformerMixin` — fit transform learned attribute underscore clone
```python
class Clip99(BaseEstimator, TransformerMixin):
    def __init__(self, q=0.99):
        self.q = q                                    # store args unchanged
    def fit(self, X, y=None):
        self.upper_ = np.nanquantile(np.asarray(X, float), self.q, axis=0)   # learned → ends in _
        return self
    def transform(self, X):
        return np.minimum(np.asarray(X, float), self.upper_)
```
- `__init__` only stores arguments (needed by `clone` and grid search). `fit` learns and returns `self`. `transform` only uses what `fit` learned.

### SPL-9 · Class imbalance
`@split` `fn:LogisticRegression` `arg:class_weight` — minority class weights balanced macro f1
```python
LogisticRegression(class_weight="balanced", max_iter=1000)
```
- Try this first. Evaluate with macro-F1 and per-class recall, not accuracy.

---

## 24. Hugging Face and LLM data `@hf`

### TOK-1 · Tokenize with the model's own tokenizer
`@hf` `fn:AutoTokenizer` `arg:truncation` `arg:max_length` — subword wordpiece bpe input ids attention mask
```python
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
enc = tok(texts, truncation=True, max_length=128)
tok.convert_ids_to_tokens(enc["input_ids"][0])
```
- Always the same model name as the model. Leave padding to the collator (TOK-2).
- `convert_ids_to_tokens` shows the subword pieces (`##` = continuation in WordPiece).

### TOK-2 · Dynamic padding
`@hf` `fn:DataCollatorWithPadding` — pad per batch speed
```python
collator = DataCollatorWithPadding(tokenizer=tok)
```
- Pads each batch to its longest item, not the whole dataset to 512.

### TOK-3 · Choose `max_length` from data
`@hf` `fn:percentile` — token length distribution truncation rate p95 p99
```python
lens = np.array([len(ids) for ids in tok(texts)["input_ids"]])
np.percentile(lens, [50, 95, 99]), lens.max()
(lens > 128).mean()      # share that would be truncated
```

### HF-1 · `datasets` pipeline
`@hf` `fn:load_dataset` `fn:map` `fn:filter` `fn:class_encode_column` `fn:train_test_split` `fn:save_to_disk` `arg:batched` `arg:stratify_by_column` — hugging face dataset stratified split ClassLabel
```python
ds = load_dataset("csv", data_files="data/bitext.csv")["train"]
ds = ds.filter(lambda ex: len(ex["instruction"].strip()) > 0)
ds = ds.class_encode_column("intent")
splits = ds.train_test_split(test_size=0.2, stratify_by_column="intent", seed=42)
splits = splits.map(lambda b: tok(b["instruction"], truncation=True, max_length=128), batched=True)
splits.save_to_disk("data/bitext_tok")
names = ds.features["intent"].names          # → label2id / id2label
```
- `stratify_by_column` needs a `ClassLabel` column, hence `class_encode_column` first. `batched=True` is much faster.

### HF-2 · Chat-format JSONL
`@hf` `fn:dumps` `fn:apply_chat_template` `arg:ensure_ascii` `!trap` — fine-tuning messages role user assistant prompt template
```python
with open("train.jsonl", "w", encoding="utf-8") as f:
    for q, a in pairs:
        msg = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
        f.write(json.dumps(msg, ensure_ascii=False) + "\n")
tok.apply_chat_template(msg["messages"], tokenize=False)
```
- One example per line. `ensure_ascii=False` keeps Bangla readable.
- Never build the prompt format by hand: each model family has its own special tokens.
- Validate each line (valid JSON, roles alternate, no empty content, within token limit) and quarantine failures.

### HF-3 · Exact dedup by hash
`@hf` `@dup` `fn:sha1` — hash normalized text fingerprint
```python
key = s.map(lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest())
s = s[~key.duplicated()]
```

### HF-4 · Near-duplicates with MinHash + LSH
`@hf` `@dup` `fn:MinHash` `fn:MinHashLSH` `arg:threshold` `!trap` — jaccard shingles near duplicate clusters datasketch
```python
def minhash(text, k=3, num_perm=128):
    m, w = MinHash(num_perm=num_perm), text.split()
    for sh in {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}:
        m.update(sh.encode("utf-8"))
    return m

lsh = MinHashLSH(threshold=0.8, num_perm=128)
for i, t in enumerate(texts):
    lsh.insert(str(i), minhash(t))
lsh.query(minhash(texts[0]))     # keys of likely near-duplicates
```
- Word 3-gram shingles → MinHash signature → LSH finds candidates above ~0.8 Jaccard without comparing every pair.
- Trap: texts with fewer than 3 words produce no shingles. Handle short texts separately.

### HF-5 · Chunking rules for RAG
`@hf` — chunk size overlap tokens metadata recall@k
- Measure chunk size in tokens of the embedding model's tokenizer, not characters.
- Start with 300–500 tokens and 10–20% overlap. Structural/recursive (headings → paragraphs → sentences) for real documents.
- Keep metadata on every chunk: `source`, `section`, `chunk_index`, page, timestamp.
- Choose the size by retrieval evaluation (recall@k), not habit.

---

## 25. Production `@prod`

### PROD-1 · DataFrame schema with pandera
`@prod` `fn:DataFrameSchema` `fn:Column` `fn:Check` `arg:lazy` — validate schema dtype range allowed values unique
```python
import pandera.pandas as pa
schema = pa.DataFrameSchema({
    "ticket_id":    pa.Column("Int64", unique=True),
    "channel":      pa.Column(str, pa.Check.isin(["email", "chat", "phone", "web"]), nullable=True),
    "order_amount": pa.Column(float, pa.Check.in_range(0, 100_000, include_max=False), nullable=True),
    "text":         pa.Column(str, pa.Check.str_length(min_value=1)),
})
schema.validate(df, lazy=True)      # raises pa.errors.SchemaErrors listing every failure
```
- `lazy=True` collects all failures instead of stopping at the first. Checked with pandera 0.36 on pandas 3 `str` columns.

### PROD-2 · Save the artifact with metadata
`@prod` `fn:dump` `fn:load` `fn:sha256` — joblib model metadata reproducibility data hash versions
```python
joblib.dump(pipe, "artifacts/pipeline.joblib")
meta = {
    "data_sha256": hashlib.sha256(Path("data/bitext.csv").read_bytes()).hexdigest(),
    "rows": {"raw": n_raw, "clean": n_clean, "quarantine": n_q},
    "seed": 42, "sklearn": sklearn.__version__, "pandas": pd.__version__,
    "metrics": {"macro_f1": f1},
}
Path("artifacts/metadata.json").write_text(json.dumps(meta, indent=2))
pipe = joblib.load("artifacts/pipeline.joblib")
```
- Same commit + data hash + seed must reproduce the same metrics. Commit `uv.lock` too.

### PROD-3 · Property-based test
`@prod` `fn:given` `fn:text` — hypothesis fuzz idempotent any string
```python
from hypothesis import given, strategies as st

@given(st.text())
def test_clean_is_idempotent(s):
    once = clean_text_v2(s)
    assert clean_text_v2(once) == once
    assert once == once.strip()
```
- hypothesis generates many arbitrary Unicode strings and shrinks any failure to the smallest example.

### PROD-4 · Parametrized table of cases
`@prod` `fn:parametrize` — pytest unit test cases table
```python
@pytest.mark.parametrize("raw, expected", [
    ("  Cancel   ORDER  ", "cancel order"),
    ("<p>hi</p>", "hi"),
    ("x@y.com", "<EMAIL>"),
    ("", ""),
])
def test_clean(raw, expected):
    assert clean_text_v2(raw) == expected
```

### PROD-5 · PSI drift score
`@prod` `fn:psi` `fn:histogram` `fn:quantile` `!trap` — population stability index drift monitoring bins epsilon
```python
def psi(e, a, eps=1e-6):
    e = np.clip(np.asarray(e, float), eps, None)
    a = np.clip(np.asarray(a, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))

edges = np.unique(np.quantile(train_x, np.linspace(0, 1, 11)))
edges[0], edges[-1] = -np.inf, np.inf
e = np.histogram(train_x, edges)[0] / len(train_x)
a = np.histogram(live_x, edges)[0] / len(live_x)
psi(e, a)
```
- `psi([.25]*4, [.1, .2, .3, .4])` = 0.2282. < 0.1 stable · 0.1–0.25 watch · > 0.25 investigate.
- `eps` avoids ln(0). Open-ended outer edges keep live values outside the training range (`np.histogram` would drop them). `np.unique` removes repeated edges from ties.
- Drop NaN from `train_x` / `live_x` first.

### PROD-6 · Performance when data gets big
`@prod` `fn:read_parquet` `fn:astype` `fn:perf_counter` `fn:sql` — speed memory duckdb polars profile
```python
t0 = time.perf_counter(); df = pd.read_parquet(p, columns=["text", "intent"]); time.perf_counter() - t0
df["intent"] = df["intent"].astype("category")
duckdb.sql("SELECT intent, count(*) FROM 'data/bitext.parquet' GROUP BY 1").df()
```
- Parquet + only needed columns; `category` for repeated strings; DuckDB for SQL on files bigger than RAM.
- Measure first: `df.memory_usage(deep=True)`, `time.perf_counter`, `cProfile`.

### PROD-7 · Structured logging without PII
`@prod` `fn:dumps` — logs counts observability quarantine rate
```python
log.info(json.dumps({"step": "clean", "rows_in": n_in, "rows_out": n_out,
                     "quarantine": report, "coerced_pct": coerced_pct}))
```
- Log counts and IDs, never raw text that could contain personal data.

---

## 26. All traps at a glance (!trap)

| Symptom | Fix | Entry |
|---|---|---|
| `"NA"` (North America) became missing | `keep_default_na=False` | LOAD-2 |
| JSONL IDs lost leading zeros | `dtype=False, convert_dates=False` | LOAD-6 |
| column "doesn't exist" | BOM in the name | LOAD-8 |
| `bool("False")` is True | explicit map → `boolean` | TYPE-1, BOOL-1 |
| int column became float | `Int64` | TYPE-3 |
| `== np.nan` always False | `.isna()` | TYPE-4 |
| `truth value of a Series is ambiguous` | `&` `\|` `~` + parentheses | SEL-3 |
| chained assignment did nothing | `.loc[mask, col] = v` | COW-1 |
| rows multiplied after merge | `validate="many_to_one"` | MRG-1 |
| `"12,5"` became 125 | decimal comma before thousands | NUM-2 |
| bugs hidden as NaN | count coerced values | NUM-1 |
| day/month swapped | one explicit format per pattern | DATE-2 |
| `Mixed timezones detected` | localize naive rows | DATE-5 |
| `Invalid comparison … Timestamp` | tz-aware cutoff | DATE-6 |
| NaN counted as outlier | `& x.notna()` | OUT-2 |
| second cleaning pass deleted `<URL>` | protect placeholders | TXT-5 |
| Bangla deleted | never strip non-ASCII | TXT-7 |
| 1-char tokens vanished | `token_pattern=r"(?u)\b\w+\b"` | TFIDF-1 |
| `lowercase=True` ignored | lowercase in your preprocessor | TFIDF-5 |
| out of memory | never `.toarray()` the full matrix | TFIDF-6 |
| `Found unknown categories` | `handle_unknown="ignore"` | FEAT-3 |
| test score too good | dedup before split, report overlap | SPL-4 |
| joblib can't save a lambda | module-level function | SPL-7 |
| quality silently dropped (chat) | `apply_chat_template` | HF-2 |
| PSI = inf / NaN | ε-smoothing, open outer bins | PROD-5 |

---

## 27. Index (auto-generated from the tag lines)

Names below are bare (no `fn:` / `arg:` prefix), so a tag search never lands here. Search the bare name to use the index, then jump by entry ID.

### Functions, methods, classes

| Name | Entries |
|---|---|
| agg | GRP-1, GRP-4 |
| apply | COL-1 |
| apply_chat_template | HF-2 |
| argsort | TFIDF-8 |
| assign | COL-2 |
| astype | TYPE-2, TYPE-3, CAT-2, CAT-3, BOOL-1, PROD-6 |
| AutoTokenizer | TOK-1 |
| BaseEstimator | SPL-8 |
| BeautifulSoup | TXT-3 |
| between | SEL-3, OUT-1, OUT-2 |
| bool | TYPE-1 |
| CategoricalDtype | CAT-2 |
| Check | PROD-1 |
| class_encode_column | HF-1 |
| clip | OUT-3 |
| coef_ | TFIDF-8 |
| Column | PROD-1 |
| ColumnTransformer | FEAT-6 |
| compile | TXT-4, TXT-5, RGX-2 |
| concat | MRG-2 |
| cos | FEAT-5 |
| CountVectorizer | TFIDF-1 |
| cross_val_score | SPL-5 |
| DataCollatorWithPadding | TOK-2 |
| DataFrameSchema | PROD-1 |
| describe | INSP-1 |
| drop_duplicates | DUP-1, DUP-3 |
| dropna | MISS-1 |
| dt.dayofweek | FEAT-5 |
| dt.hour | FEAT-5 |
| dt.tz_convert | DATE-3, FEAT-5 |
| dt.tz_localize | DATE-3 |
| dtypes | TYPE-2 |
| dump | PROD-2 |
| dumps | HF-2, PROD-7 |
| duplicated | INSP-1, DUP-1, DUP-2 |
| eq | INSP-2, NUM-3 |
| fillna | MISS-1 |
| filter | HF-1 |
| fix_text | TXT-1 |
| FunctionTransformer | FEAT-2, SPL-7 |
| get_feature_names_out | TFIDF-4 |
| get_text | TXT-3 |
| given | PROD-3 |
| groupby | GRP-1, DUP-4 |
| GroupShuffleSplit | SPL-2 |
| HashingVectorizer | TFIDF-7 |
| head | INSP-1 |
| histogram | PROD-5 |
| idf_ | TFIDF-3, TFIDF-4 |
| iloc | SEL-1 |
| info | INSP-1 |
| int | TYPE-1 |
| isclose | TYPE-1 |
| isin | INSP-2, SEL-3, SPL-4 |
| isna | INSP-1, TYPE-4, MISS-1 |
| KBinsDiscretizer | FEAT-2 |
| load | PROD-2 |
| load_dataset | HF-1 |
| loc | SEL-1, SEL-2, COW-1, DATE-4 |
| log1p | OUT-3, FEAT-2 |
| LogisticRegression | SPL-9 |
| lt | NUM-3 |
| make_pipeline | FEAT-6 |
| map | COL-1, CAT-1, BOOL-1, HF-1 |
| mask | NUM-2, OUT-1 |
| melt | RSH-2 |
| memory_usage | INSP-4 |
| merge | MRG-1 |
| MinHash | HF-4 |
| MinHashLSH | HF-4 |
| MinMaxScaler | FEAT-1 |
| nnz | TFIDF-6 |
| normalize | TXT-2 |
| notna | TYPE-4 |
| nunique | INSP-1, INSP-3, GRP-4, DUP-4 |
| OneHotEncoder | FEAT-3 |
| OrdinalEncoder | FEAT-3 |
| parametrize | PROD-4 |
| percentile | TOK-3 |
| perf_counter | PROD-6 |
| Pipeline | FEAT-6 |
| pivot_table | RSH-1 |
| psi | PROD-5 |
| quantile | OUT-2, PROD-5 |
| query | SEL-4, COL-2 |
| read_csv | LOAD-1, LOAD-2, LOAD-3, LOAD-4 |
| read_excel | LOAD-5 |
| read_json | LOAD-5, LOAD-6 |
| read_parquet | LOAD-5, PROD-6 |
| reset_index | COL-2 |
| RobustScaler | FEAT-1 |
| round | TYPE-1 |
| sample | INSP-1 |
| save_to_disk | HF-1 |
| select | QUA-1 |
| sha1 | HF-3 |
| sha256 | PROD-2 |
| shape | INSP-1 |
| SimpleImputer | FEAT-4 |
| sin | FEAT-5 |
| sort_values | SPL-3 |
| sorted | TFIDF-9 |
| sql | PROD-6 |
| StandardScaler | FEAT-1 |
| std | OUT-3 |
| str.casefold | STR-1 |
| str.contains | STR-2, TXT-6, RGX-2 |
| str.extract | STR-2, RGX-2 |
| str.fullmatch | STR-2, DATE-1 |
| str.isupper | STR-2, TXT-6 |
| str.join | STR-1 |
| str.len | STR-2 |
| str.lower | STR-1, CAT-1, DUP-3 |
| str.replace | STR-1, NUM-2, TXT-4, RGX-2 |
| str.split | STR-1, DUP-3 |
| str.startswith | STR-2 |
| str.strip | INSP-2, STR-1, CAT-1 |
| str.translate | STR-3 |
| StratifiedGroupKFold | SPL-2 |
| StratifiedKFold | SPL-5 |
| sub | RGX-2 |
| TargetEncoder | FEAT-3 |
| text | PROD-3 |
| TfidfTransformer | TFIDF-7 |
| TfidfVectorizer | TFIDF-2, TFIDF-3, TFIDF-5 |
| TimeSeriesSplit | SPL-3 |
| Timestamp | DATE-6 |
| to_csv | LOAD-7 |
| to_datetime | DATE-2, DATE-4, DATE-5 |
| to_json | LOAD-7 |
| to_numeric | TYPE-3, NUM-1, NUM-2 |
| to_parquet | LOAD-7 |
| toarray | TFIDF-6 |
| train_test_split | SPL-1, HF-1 |
| transform | GRP-1, GRP-2, GRP-3, DUP-4 |
| TransformerMixin | SPL-8 |
| unescape | TXT-3 |
| value_counts | INSP-1, INSP-3, GRP-3, DUP-4, QUA-1 |
| vocabulary_ | TFIDF-4 |

### Arguments

| Argument | Entries |
|---|---|
| add_indicator | FEAT-4 |
| aggfunc | RSH-1 |
| analyzer | TFIDF-2 |
| batched | HF-1 |
| case | STR-2 |
| categories | FEAT-3 |
| chunksize | LOAD-3, LOAD-4 |
| class_weight | SPL-9 |
| convert_dates | LOAD-6 |
| deep | INSP-4 |
| drop | COL-2 |
| dtype | LOAD-2, LOAD-6 |
| encoding | LOAD-3 |
| engine | LOAD-3 |
| ensure_ascii | HF-2 |
| errors | NUM-1, DATE-2 |
| expand | STR-2 |
| format | DATE-2 |
| groups | SPL-2 |
| handle_unknown | FEAT-3 |
| how | MRG-1 |
| id_vars | RSH-2 |
| ignore_index | MRG-2 |
| index | LOAD-7 |
| indicator | MRG-1 |
| keep | DUP-2 |
| keep_default_na | LOAD-2 |
| lazy | PROD-1 |
| lines | LOAD-5, LOAD-7 |
| lowercase | TFIDF-5 |
| max_df | TFIDF-2 |
| max_features | TFIDF-2 |
| max_length | TOK-1 |
| min_df | TFIDF-2 |
| min_frequency | FEAT-3 |
| n_features | TFIDF-7 |
| na_values | LOAD-3 |
| ngram_range | TFIDF-2 |
| nrows | LOAD-3 |
| ordered | CAT-2 |
| orient | LOAD-7 |
| preprocessor | TFIDF-5 |
| random_state | SPL-1 |
| scoring | SPL-5 |
| sep | LOAD-3 |
| strategy | FEAT-4 |
| stratify | SPL-1 |
| stratify_by_column | HF-1 |
| sublinear_tf | TFIDF-2 |
| subset | MISS-1, DUP-2 |
| threshold | HF-4 |
| token_pattern | TFIDF-1 |
| truncation | TOK-1 |
| unit | DATE-2 |
| usecols | LOAD-3 |
| utc | DATE-2 |
| validate | MRG-1 |

### Error and warning messages

| Error key | Entries |
|---|---|
| ambiguous | SEL-3 |
| cannot-safely-cast | TYPE-3 |
| chained-assignment | COW-1 |
| invalid-comparison | DATE-6 |
| invalid-literal | TYPE-1 |
| keyerror-bom | LOAD-8 |
| merge-keys-not-unique | MRG-1 |
| mixed-timezones | DATE-5 |
| pickle-lambda | SPL-7 |
| unknown-categories | FEAT-3 |

_107 entries · 140 functions · 57 arguments · 10 error keys._
