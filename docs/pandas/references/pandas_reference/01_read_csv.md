# `pandas.read_csv`

> **Tier:** Almost daily · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Reads a delimited text file (CSV, TSV, pipe-separated …) into a DataFrame. It decides column names, types, missing values and dates while parsing.

**Where you'll use it in the ladder:** Golden sets and labelled data in S1/S5 (`golden.csv`), eval result tables in S11/S17, benchmark logs in S25, any dataset you download for a project.

**Returns:** A `DataFrame`. With `iterator=True` or `chunksize=…` you get a `TextFileReader` instead, which yields DataFrames one chunk at a time.

```python
pandas.read_csv(
    filepath_or_buffer,
    *,
    sep=<no_default>,
    delimiter=<no_default>,
    header='infer',
    names=<no_default>,
    index_col=None,
    usecols=None,
    dtype=None,
    engine=None,
    converters=None,
    true_values=None,
    false_values=None,
    skipinitialspace=False,
    skiprows=None,
    skipfooter=0,
    nrows=None,
    na_values=None,
    keep_default_na=True,
    na_filter=True,
    skip_blank_lines=True,
    parse_dates=None,
    date_format=None,
    dayfirst=False,
    cache_dates=True,
    iterator=False,
    chunksize=None,
    compression='infer',
    thousands=None,
    decimal='.',
    lineterminator=None,
    quotechar='"',
    quoting=0,
    doublequote=True,
    escapechar=None,
    comment=None,
    encoding=None,
    encoding_errors='strict',
    dialect=None,
    on_bad_lines='error',
    low_memory=True,
    memory_map=False,
    float_precision=None,
    storage_options=None,
    dtype_backend=<no_default>,
)
```

`read_csv` has 49 parameters. You'll use about 10 of them regularly: `sep`, `usecols`, `dtype`, `index_col`, `na_values`, `parse_dates`, `nrows`, `chunksize`, `encoding`, `on_bad_lines`. The rest exist for messy real-world files. Every one of them is shown below on small inline CSV strings built from the ticket data, so you can see exactly what it changes.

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

## 1. filepath_or_buffer — where the data comes from

A path, a URL, or anything with a `.read()` method. `StringIO` is handy for tests and for the small examples in this file.

```python
pd.read_csv('tickets.csv').shape
```

```
(32, 13)
```

```python
from io import StringIO
raw = "ticket_id,gold,pred\nT001,billing,billing\nT006,billing,delivery\n"
pd.read_csv(StringIO(raw))
```

```
  ticket_id     gold      pred
0      T001  billing   billing
1      T006  billing  delivery
```

URLs work the same way (`http`, `https`, `s3://`, `gs://` …):

```python
pd.read_csv("https://huggingface.co/datasets/<user>/<repo>/resolve/main/golden.csv")
```

## 2. sep / delimiter — the field separator

Default is `,`. `delimiter` is just an alias: pass one of them, never both.

```python
raw = "ticket_id|lang|pred\nT002|banglish|delivery\nT004|en|technical\n"
pd.read_csv(StringIO(raw), sep="|")
```

```
  ticket_id      lang       pred
0      T002  banglish   delivery
1      T004        en  technical
```

Tab-separated (`.tsv`) files use `sep='\t'`. `delimiter` does the same job:

```python
raw = "ticket_id\tconfidence\nT001\t0.92\nT002\t0.81\n"
pd.read_csv(StringIO(raw), delimiter="\t")
```

```
  ticket_id  confidence
0      T001        0.92
1      T002        0.81
```

A separator longer than one character is treated as a **regex** (python engine). Here it handles ` | ` with uneven spaces:

```python
raw = "ticket_id | pred\nT001 |billing\nT002|  delivery\n"
pd.read_csv(StringIO(raw), sep=r"\s*\|\s*", engine="python")
```

```
  ticket_id      pred
0      T001   billing
1      T002  delivery
```

`sep=None` asks the python engine to **sniff** the separator:

```python
raw = "ticket_id;pred;confidence\nT001;billing;0.92\nT006;delivery;0.55\n"
pd.read_csv(StringIO(raw), sep=None, engine="python")
```

```
  ticket_id      pred  confidence
0      T001   billing        0.92
1      T006  delivery        0.55
```

```python
pd.read_csv(StringIO(raw), sep=";", delimiter=";")
```

```
ValueError: Specified a sep and a delimiter; you can only specify one.
```

## 3. header / names — where column names come from

`header='infer'` (default) means row 0 holds the names, unless you pass `names`. Then the file is assumed to have no header.

```python
raw = "T001,billing,0.92\nT006,delivery,0.55\n"       # no header row
pd.read_csv(StringIO(raw), header=None)
```

```
      0         1     2
0  T001   billing  0.92
1  T006  delivery  0.55
```

```python
pd.read_csv(StringIO(raw), names=["ticket_id", "pred", "confidence"])
```

```
  ticket_id      pred  confidence
0      T001   billing        0.92
1      T006  delivery        0.55
```

Some exports put junk above the real header. `header=1` uses the second line as the names:

```python
raw = "exported 2026-11-10 by TicketTagger\nticket_id,pred\nT001,billing\nT002,delivery\n"
pd.read_csv(StringIO(raw), header=1)
```

```
  ticket_id      pred
0      T001   billing
1      T002  delivery
```

If the file *has* a header but you want your own names, pass both. `header=0` says "row 0 is a header, replace it":

```python
raw = "id,p\nT001,billing\n"
pd.read_csv(StringIO(raw), header=0, names=["ticket_id", "pred"])
```

```
  ticket_id     pred
0      T001  billing
```

A list such as `header=[0, 1]` builds MultiIndex columns from two header rows:

```python
raw = "model,tfidf,llm\nmetric,acc,acc\nrun1,0.67,0.82\n"
pd.read_csv(StringIO(raw), header=[0, 1], index_col=0)
```

```
model  tfidf   llm
metric   acc   acc
run1    0.67  0.82
```

## 4. index_col — use a column as the row index

```python
pd.read_csv('tickets.csv', index_col='ticket_id').iloc[:3, :4]
```

```
                 created_at   channel      lang                                text
ticket_id                                                                          
T001       2026-11-01 09:12     email        en  Refund not received for order 1043
T002       2026-11-01 10:05      chat  banglish         amar parcel ekhono ashe nai
T003       2026-11-01 14:40  facebook  banglish  password reset link kaj kortese na
```

`index_col=0` uses the first column by position. `index_col=False` stops pandas using the first column as the index when every data row has one extra trailing separator:

```python
raw = "ticket_id,pred\nT001,billing,\nT002,delivery,\n"   # trailing commas
print(pd.read_csv(StringIO(raw)))
print(pd.read_csv(StringIO(raw), index_col=False))
```

```
     ticket_id  pred
T001   billing   NaN
T002  delivery   NaN
  ticket_id      pred
0      T001   billing
1      T002  delivery
```

## 5. usecols — read only some columns

On wide files this saves both memory and time, because the other columns are never parsed.

```python
pd.read_csv('tickets.csv', usecols=['ticket_id', 'gold', 'pred']).head(3)
```

```
  ticket_id      gold      pred
0      T001   billing   billing
1      T002  delivery  delivery
2      T003   account   account
```

A callable receives each column name and returns `True` to keep it:

```python
pd.read_csv('tickets.csv', usecols=lambda c: c in {'ticket_id', 'model'} or c.endswith('_ms')).head(3)
```

```
  ticket_id  model  latency_ms
0      T001  tfidf        12.0
1      T002    llm       640.0
2      T003    llm       710.0
```

The output keeps the **file's** column order, not the order of your list.

## 6. dtype — force column types

Without `dtype`, pandas guesses. Forcing types saves memory and stops surprises, for example IDs like `00123` losing their zeros.

```python
pd.read_csv('tickets.csv').dtypes[['tokens', 'latency_ms', 'model']]
```

```
tokens          int64
latency_ms    float64
model             str
dtype: object
```

```python
t = pd.read_csv("tickets.csv", dtype={"tokens": "int32", "latency_ms": "Float64", "model": "category"})
t.dtypes[["tokens", "latency_ms", "model"]]
```

```
tokens           int32
latency_ms     Float64
model         category
dtype: object
```

`Float64` (capital F) is the nullable float: the missing latency shows as `<NA>`, not `NaN`:

```python
t["latency_ms"].iloc[20:23]
```

```
20    730.0
21     10.0
22     <NA>
Name: latency_ms, dtype: Float64
```

Leading zeros survive only if the column is read as a string:

```python
raw = "order_id,amount\n00123,500\n00456,250\n"
print(pd.read_csv(StringIO(raw)))
print(pd.read_csv(StringIO(raw), dtype={"order_id": "str"}))
```

```
   order_id  amount
0       123     500
1       456     250
  order_id  amount
0    00123     500
1    00456     250
```

## 7. engine — which parser runs

| Engine | Speed | Notes |
|---|---|---|
| `'c'` (default) | fast | supports almost everything |
| `'python'` | slow | needed for regex `sep`, `sep=None`, `skipfooter`, callable `on_bad_lines` |
| `'pyarrow'` | fastest, multithreaded | some options are not supported |

```python
pd.read_csv('tickets.csv', engine='pyarrow').shape
```

```
(32, 13)
```

Unsupported options fail loudly with `pyarrow`:

```python
pd.read_csv('tickets.csv', engine='pyarrow', skipfooter=1)
```

```
ValueError: The 'skipfooter' option is not supported with the 'pyarrow' engine
```

## 8. converters — run a function on each raw value

Each function receives the **raw string** of one cell. Here the pipe-separated tags become real Python lists (empty cells arrive as `''`):

```python
t = pd.read_csv("tickets.csv", converters={"tags": lambda s: s.split("|") if s else []})
t[["ticket_id", "tags"]].head(4)
```

```
  ticket_id              tags
0      T001  [refund, urgent]
1      T002            [late]
2      T003           [login]
3      T004      [crash, app]
```

```python
type(t.loc[0, "tags"]), t.loc[0, "tags"]
```

```
(<class 'list'>, ['refund', 'urgent'])
```

If you set both `dtype` and `converters` for the same column, the converter wins and pandas warns.

## 9. true_values / false_values — custom booleans

Human-reviewed exports often use `yes`/`no` or `Y`/`N`.

```python
raw = "ticket_id,reviewed\nT001,yes\nT006,no\nT011,yes\n"
print(pd.read_csv(StringIO(raw)).dtypes["reviewed"])
pd.read_csv(StringIO(raw), true_values=["yes"], false_values=["no"])
```

```
str
  ticket_id  reviewed
0      T001      True
1      T006     False
2      T011      True
```

A column becomes `bool` only when **every** value matches one of the two lists.

## 10. skipinitialspace — spaces after the separator

```python
raw = "ticket_id, pred\nT001, billing\nT002, delivery\n"
print(pd.read_csv(StringIO(raw)).columns.tolist())
print(pd.read_csv(StringIO(raw), skipinitialspace=True).columns.tolist())
```

```
['ticket_id', ' pred']
['ticket_id', 'pred']
```

Without it, the column is literally named `' pred'` with a leading space, and `df['pred']` raises `KeyError`.

## 11. skiprows / skipfooter / nrows — read part of the file

`nrows` reads only the first n **data** rows. It's a quick way to peek at a huge file:

```python
pd.read_csv('tickets.csv', nrows=3)[['ticket_id', 'gold']]
```

```
  ticket_id      gold
0      T001   billing
1      T002  delivery
2      T003   account
```

`skiprows` takes an int (skip that many lines at the top, header included), a list of line numbers (0 = header line), or a callable:

```python
pd.read_csv('tickets.csv', skiprows=[1, 2, 3], nrows=3)[['ticket_id', 'gold']]
```

```
  ticket_id       gold
0      T004  technical
1      T005    billing
2      T006    billing
```

The callable gets the line number. This keeps the header and every 8th row: a cheap systematic sample of a big file.

```python
pd.read_csv('tickets.csv', skiprows=lambda i: i > 0 and i % 8 != 0)[['ticket_id', 'gold']]
```

```
  ticket_id     gold
0      T007  account
1      T015  billing
2      T022  billing
3      T030      NaN
```

`skipfooter` drops lines at the end, such as totals rows. It needs `engine='python'`:

```python
raw = "model,correct\ntfidf,10\nllm,14\nTOTAL,24\n"
pd.read_csv(StringIO(raw), skipfooter=1, engine="python")
```

```
   model  correct
0  tfidf       10
1    llm       14
```

## 12. na_values / keep_default_na / na_filter — what counts as missing

By default `''`, `NA`, `N/A`, `NaN`, `null`, `None` and a few others become NaN. Labelling tools invent their own markers:

```python
raw = "ticket_id,gold\nT001,billing\nT025,-\nT030,unlabeled\nT031,NA\n"
pd.read_csv(StringIO(raw), na_values=["-", "unlabeled"])
```

```
  ticket_id     gold
0      T001  billing
1      T025      NaN
2      T030      NaN
3      T031      NaN
```

A dict applies markers per column only:

```python
pd.read_csv(StringIO(raw), na_values={"gold": ["-"]})
```

```
  ticket_id       gold
0      T001    billing
1      T025        NaN
2      T030  unlabeled
3      T031        NaN
```

`keep_default_na=False` turns off the built-in list. Now the literal string `NA` stays text (useful if `NA` means "North America"), and only your markers count:

```python
pd.read_csv(StringIO(raw), keep_default_na=False, na_values=["-"])
```

```
  ticket_id       gold
0      T001    billing
1      T025        NaN
2      T030  unlabeled
3      T031         NA
```

`na_filter=False` disables missing-value detection entirely. It's faster on files you know are complete, but empty cells become `''`:

```python
pd.read_csv("tickets.csv", na_filter=False).loc[25:26, ["ticket_id", "gold"]]
```

```
   ticket_id       gold
25      T024  technical
26      T025           
```

## 13. skip_blank_lines — empty lines

```python
raw = "ticket_id,pred\nT001,billing\n\nT002,delivery\n"
print(pd.read_csv(StringIO(raw)))
print(pd.read_csv(StringIO(raw), skip_blank_lines=False))
```

```
  ticket_id      pred
0      T001   billing
1      T002  delivery
  ticket_id      pred
0      T001   billing
1       NaN       NaN
2      T002  delivery
```

## 14. parse_dates / date_format / dayfirst / cache_dates — dates

Without `parse_dates`, `created_at` is plain text (`str`), so you can't do `.dt.hour` or resample on it.

```python
t = pd.read_csv("tickets.csv", parse_dates=["created_at"])
print(t["created_at"].dtype)
t["created_at"].dt.day_name().head(3)
```

```
datetime64[us]
0    Sunday
1    Sunday
2    Sunday
Name: created_at, dtype: str
```

`date_format` gives the exact format. That's faster and unambiguous, and in pandas 3 it's the way to handle non-ISO dates:

```python
raw = "ticket_id,created\nT001,01/11/2026\nT002,13/11/2026\n"
pd.read_csv(StringIO(raw), parse_dates=["created"], date_format="%d/%m/%Y")
```

```
  ticket_id    created
0      T001 2026-11-01
1      T002 2026-11-13
```

`dayfirst=True` reads `01/11/2026` as 1 November instead of 11 January:

```python
raw = "ticket_id,created\nT001,01/11/2026\nT002,02/11/2026\n"
print(pd.read_csv(StringIO(raw), parse_dates=["created"])["created"].tolist())
print(pd.read_csv(StringIO(raw), parse_dates=["created"], dayfirst=True)["created"].tolist())
```

```
[Timestamp('2026-01-11 00:00:00'), Timestamp('2026-02-11 00:00:00')]
[Timestamp('2026-11-01 00:00:00'), Timestamp('2026-11-02 00:00:00')]
```

`cache_dates=True` (default) converts each unique date string once and reuses the result. It's a big win on log files where the same timestamps repeat; turning it off only costs speed:

```python
pd.read_csv("tickets.csv", parse_dates=["created_at"], cache_dates=False)["created_at"].dtype
```

```
datetime64[us]
```

## 15. iterator / chunksize — files bigger than RAM

With `chunksize`, you get a reader that yields DataFrames. Aggregate as you go and never hold the whole file in memory. This is how you'd sum tokens over a 20 GB log:

```python
total_tokens, n_rows = 0, 0
with pd.read_csv("tickets.csv", chunksize=10) as reader:
    for chunk in reader:
        total_tokens += chunk["tokens"].sum()
        n_rows += len(chunk)
print(n_rows, total_tokens)
```

```
32 3916
```

`iterator=True` returns the same kind of reader, but you pull chunks of any size yourself:

```python
reader = pd.read_csv("tickets.csv", iterator=True)
first = reader.get_chunk(2)
nxt = reader.get_chunk(3)
reader.close()
print(first[["ticket_id"]].T)
print(nxt[["ticket_id"]].T)
```

```
              0     1
ticket_id  T001  T002
              2     3     4
ticket_id  T003  T004  T005
```

## 16. compression — compressed files

`'infer'` (default) picks the codec from the extension (`.gz`, `.bz2`, `.zip`, `.xz`, `.zst`, `.tar`).

```python
pd.read_csv("tickets.csv").to_csv("tickets.csv.gz", index=False)
pd.read_csv("tickets.csv.gz").shape
```

```
(32, 13)
```

If the extension is misleading, name the codec:

```python
import shutil
shutil.copy("tickets.csv.gz", "tickets.data")
pd.read_csv("tickets.data", compression="gzip").shape
```

```
(32, 13)
```

## 17. thousands / decimal — number formats

Cost exports from some tools write `1,234.5`; European tools write `1.234,5`.

```python
raw = "model,tokens\ntfidf,0\nllm,\"4,128\"\n"
print(pd.read_csv(StringIO(raw)).dtypes["tokens"])
pd.read_csv(StringIO(raw), thousands=",")
```

```
str
   model  tokens
0  tfidf       0
1    llm    4128
```

```python
raw = "model;cost_eur\nllm;1.234,50\ntfidf;0,00\n"
pd.read_csv(StringIO(raw), sep=";", thousands=".", decimal=",")
```

```
   model  cost_eur
0    llm    1234.5
1  tfidf       0.0
```

## 18. lineterminator — unusual line endings

Rarely needed. `\r\n` (Windows) is already handled. Use it only when a system writes a custom single-character row terminator (C engine only):

```python
raw = "ticket_id,pred~T001,billing~T002,delivery~"
pd.read_csv(StringIO(raw), lineterminator="~")
```

```
  ticket_id      pred
0      T001   billing
1      T002  delivery
```

## 19. quotechar / quoting / doublequote / escapechar — commas and quotes inside text

Ticket text often contains commas. A proper CSV wraps such fields in quotes, and a quote inside a quoted field is doubled (`""`). That's `doublequote=True`, the default:

```python
raw = 'ticket_id,text\nT014,"product vul ashche, change korbo"\nT099,"He said ""refund now"""\n'
pd.read_csv(StringIO(raw))
```

```
  ticket_id                              text
0      T014  product vul ashche, change korbo
1      T099              He said "refund now"
```

Some systems quote with `'` instead (`quotechar`):

```python
raw = "ticket_id,text\nT014,'product vul ashche, change korbo'\n"
pd.read_csv(StringIO(raw), quotechar="'")
```

```
  ticket_id                              text
0      T014  product vul ashche, change korbo
```

Others escape quotes with a backslash instead of doubling them. Then you need `doublequote=False` plus `escapechar`:

```python
raw = 'ticket_id,text\nT099,"He said \\"refund now\\""\n'
pd.read_csv(StringIO(raw), doublequote=False, escapechar="\\")
```

```
  ticket_id                  text
0      T099  He said "refund now"
```

`quoting` takes a `csv` module constant. `csv.QUOTE_NONE` means quotes are ordinary characters and stay in the data:

```python
import csv
raw = 'ticket_id,text\nT001,"Refund not received"\n'
pd.read_csv(StringIO(raw), quoting=csv.QUOTE_NONE)
```

```
  ticket_id                   text
0      T001  "Refund not received"
```

## 20. comment — ignore annotations

Hand-made golden sets often carry notes. Everything after the comment character is ignored, and lines that start with it are skipped:

```python
raw = "# golden set v3, labelled by Abdullah\nticket_id,gold\nT001,billing   # checked twice\nT006,billing\n"
pd.read_csv(StringIO(raw), comment="#", skipinitialspace=True)
```

```
  ticket_id        gold
0      T001  billing   
1      T006     billing
```

Note the value `'billing   '` keeps its trailing spaces before `#`. Clean them with `.str.strip()`.

## 21. encoding / encoding_errors — bytes → text

The default is UTF-8. Excel's "CSV UTF-8" adds a BOM, which ends up glued to the first column name. `utf-8-sig` removes it:

```python
with open("bom.csv", "w", encoding="utf-8-sig") as f:
    f.write("ticket_id,pred\nT001,billing\n")
print(pd.read_csv("bom.csv").columns.tolist())
print(pd.read_csv("bom.csv", encoding="utf-8-sig").columns.tolist())
```

```
['ticket_id', 'pred']
['ticket_id', 'pred']
```

A file in another encoding fails as UTF-8. `encoding_errors='replace'` loads it anyway and marks the bad bytes with `�`. That's useful to locate them; `encoding='latin-1'` would read it correctly:

```python
with open("latin.csv", "wb") as f:
    f.write("ticket_id,text\nT900,café closed\n".encode("latin-1"))
print(pd.read_csv("latin.csv"))
```

```
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9 in position 3: invalid continuation byte
```

```python
print(pd.read_csv("latin.csv", encoding_errors="replace"))
print(pd.read_csv("latin.csv", encoding="latin-1"))
```

```
  ticket_id         text
0      T900  caf� closed
  ticket_id         text
0      T900  café closed
```

Bangla text in UTF-8 needs nothing special: the default encoding handles it.

## 22. dialect — bundled CSV settings

A `csv.Dialect` sets the separator, quote character and so on in one object. The dialect's settings take priority over `sep`/`quotechar` passed alongside it.

```python
import csv
raw = "ticket_id\tpred\nT001\tbilling\n"
pd.read_csv(StringIO(raw), dialect=csv.excel_tab)
```

```
  ticket_id     pred
0      T001  billing
```

## 23. on_bad_lines — rows with too many fields

This is common with text from LLM outputs that contains unquoted commas.

```python
raw = "ticket_id,pred\nT001,billing\nT014,billing,EXTRA\nT002,delivery\n"
pd.read_csv(StringIO(raw))                                # 'error' (default)
```

```
ParserError: Error tokenizing data. C error: Expected 2 fields in line 3, saw 3
```

```python
pd.read_csv(StringIO(raw), on_bad_lines="skip")
```

```
  ticket_id      pred
0      T001   billing
1      T002  delivery
```

```python
pd.read_csv(StringIO(raw), on_bad_lines="warn")
```

```
  ticket_id      pred
0      T001   billing
1      T002  delivery
ParserWarning: Skipping line 3: expected 2 fields, saw 3
```

A callable (python engine) receives the split fields and returns a fixed list, or `None` to drop the row. Here the extra fields are joined back into the last column:

```python
pd.read_csv(StringIO(raw), on_bad_lines=lambda f: [f[0], ",".join(f[1:])], engine="python")
```

```
  ticket_id           pred
0      T001        billing
1      T014  billing,EXTRA
2      T002       delivery
```

Rows with **too few** fields are not "bad": the missing cells just become NaN.

## 24. low_memory / memory_map / float_precision — performance knobs

- **`low_memory=True`** (default): the C engine parses in internal chunks. If one column holds numbers in early rows and text later, chunks can disagree, and you get a `DtypeWarning` plus a mixed-type column. The real fix is `dtype=...`; `low_memory=False` parses the whole column at once.
- **`memory_map=True`**: maps a local file into memory instead of reading it through Python I/O. It can help on large local files and has no effect on results.
- **`float_precision`**: **deprecated in pandas 3.1.** All modes now use the same float converter, so the three settings give identical results (see below). Just don't pass it.

```python
raw = "x\n0.30000000000000004\n"
for fp in [None, "legacy", "round_trip"]:
    print(fp, repr(pd.read_csv(StringIO(raw), float_precision=fp)["x"][0]))
```

```
None np.float64(0.30000000000000004)
legacy np.float64(0.30000000000000004)
round_trip np.float64(0.30000000000000004)
Pandas4Warning: The 'float_precision' argument is deprecated. Use the default float precision instead.
```

```python
pd.read_csv("tickets.csv", low_memory=False, memory_map=True).shape
```

```
(32, 13)
```

## 25. storage_options — remote storage

This is a dict passed to `fsspec` for remote paths: credentials for `s3://`, extra HTTP headers for `https://`. It doesn't apply to local files. It needs the matching package (`s3fs`, `gcsfs`) and network access, so it isn't run here:

```python
pd.read_csv("s3://my-bucket/golden.csv",
            storage_options={"key": "...", "secret": "...", "client_kwargs": {"endpoint_url": "http://localhost:9000"}})
pd.read_csv("https://example.com/data.csv", storage_options={"User-Agent": "tickettagger/0.1"})
```

## 26. dtype_backend — nullable or Arrow dtypes everywhere

`'numpy_nullable'` gives types that can hold missing values: `tokens` becomes the nullable `Int64`, and `latency_ms` becomes the nullable `Float64` (its missing value shows as `<NA>` instead of `NaN`). `'pyarrow'` uses Arrow types, which are faster and lighter for strings.

```python
pd.read_csv("tickets.csv", dtype_backend="numpy_nullable").dtypes[["tokens", "latency_ms", "gold"]]
```

```
tokens          Int64
latency_ms    Float64
gold           string
dtype: object
```

```python
pd.read_csv("tickets.csv", dtype_backend="pyarrow").dtypes[["tokens", "latency_ms", "gold"]]
```

```
tokens         int64[pyarrow]
latency_ms    double[pyarrow]
gold          string[pyarrow]
dtype: object
```

## Gotchas

- In pandas 3, text columns load as the `str` dtype (Arrow-backed when `pyarrow` is installed), not `object`. `df.dtypes` shows `str`.
- An integer column with any missing cell is read as `float64` (`latency_ms` here). Use `dtype={'col': 'Int64'}` or `dtype_backend='numpy_nullable'` to keep integers.
- Always check `df.shape` and `df.dtypes` after loading. Most silent bugs (a wrong separator, a lost header, numbers read as text) show up there.
- For anything larger than about 1 GB, think about `usecols` + `dtype` + `chunksize`, or Parquet/DuckDB (S32).

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `filepath_or_buffer` | required | path, URL, or file-like object (`StringIO`, open file) |
| `sep` | `<no_default>` | field separator; `None` = sniff it (python engine); regex allowed |
| `delimiter` | `<no_default>` | alias of `sep`; don't pass both |
| `header` | `'infer'` | row number(s) holding column names; `None` = no header row |
| `names` | `<no_default>` | column names to use (replaces/creates the header) |
| `index_col` | `None` | column(s) to use as the row index; `False` = never use the first column |
| `usecols` | `None` | read only these columns (list or callable) |
| `dtype` | `None` | force column types, e.g. `{'tokens': 'int32'}` |
| `engine` | `None` | `'c'` (default, fast) · `'python'` (most features) · `'pyarrow'` (fastest, multithreaded) |
| `converters` | `None` | `{col: function}` applied to each raw string |
| `true_values` | `None` | extra strings to read as `True` |
| `false_values` | `None` | extra strings to read as `False` |
| `skipinitialspace` | `False` | strip spaces right after the separator |
| `skiprows` | `None` | row numbers (or count, or callable) to skip at the top |
| `skipfooter` | `0` | number of lines to drop at the end (python engine) |
| `nrows` | `None` | read only the first n data rows |
| `na_values` | `None` | extra strings to treat as NaN (global or per column) |
| `keep_default_na` | `True` | keep the built-in NaN strings (`''`, `'NA'`, `'null'`, …) |
| `na_filter` | `True` | `False` = don't detect NaN at all (faster on clean files) |
| `skip_blank_lines` | `True` | skip empty lines instead of making all-NaN rows |
| `parse_dates` | `None` | columns to parse as datetimes |
| `date_format` | `None` | explicit format for `parse_dates` (e.g. `'%d/%m/%Y'`) |
| `dayfirst` | `False` | read `01/02` as 1 February |
| `cache_dates` | `True` | cache repeated date strings while parsing (speed) |
| `iterator` | `False` | return a reader you call `.get_chunk(n)` on |
| `chunksize` | `None` | return a reader yielding DataFrames of this many rows |
| `compression` | `'infer'` | `'infer'` from extension, or `'gzip'`, `'zip'`, `'zstd'`, … |
| `thousands` | `None` | thousands separator in numbers (`','` → `1,234`) |
| `decimal` | `'.'` | decimal point character (`','` for European files) |
| `lineterminator` | `None` | single character that ends a line (C engine) |
| `quotechar` | `'"'` | character that wraps fields containing the separator |
| `quoting` | `0` | `csv.QUOTE_*` constant controlling quote handling |
| `doublequote` | `True` | `""` inside a quoted field means one `"` |
| `escapechar` | `None` | character that escapes the next one (e.g. `\\`) |
| `comment` | `None` | ignore the rest of a line after this character |
| `encoding` | `None` | text encoding (`'utf-8'`, `'utf-8-sig'`, `'latin-1'`, …) |
| `encoding_errors` | `'strict'` | what to do with undecodable bytes (`'strict'`, `'replace'`, `'ignore'`) |
| `dialect` | `None` | a `csv.Dialect` bundling sep/quote settings |
| `on_bad_lines` | `'error'` | rows with too many fields: `'error'`, `'warn'`, `'skip'`, or a callable |
| `low_memory` | `True` | parse in internal chunks (less RAM, possible mixed-type columns) |
| `memory_map` | `False` | memory-map the file instead of reading it (local files) |
| `float_precision` | `None` | **deprecated in 3.1** — all modes use the same converter; omit it |
| `storage_options` | `None` | credentials/options for remote storage (S3, GCS, HTTP headers) |
| `dtype_backend` | `<no_default>` | `'numpy_nullable'` or `'pyarrow'` dtypes for all columns |
