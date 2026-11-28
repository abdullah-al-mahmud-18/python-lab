import pandas as pd
from h import S, md, py, norun

DOC = "https://pandas.pydata.org/docs/reference/api/"

# ============================================================== read_csv
read_csv = dict(
    slug="read_csv", file="01_read_csv", tier="daily", title="pandas.read_csv", obj=pd.read_csv,
    url=DOC + "pandas.read_csv.html",
    what="Reads a delimited text file (CSV, TSV, pipe-separated …) into a DataFrame. It decides column names, types, missing values and dates while parsing.",
    ladder="Golden sets and labelled data in S1/S5 (`golden.csv`), eval result tables in S11/S17, benchmark logs in S25, any dataset you download for a project.",
    returns="A `DataFrame`. With `iterator=True` or `chunksize=…` you get a `TextFileReader` instead, which yields DataFrames one chunk at a time.",
    intro="""
`read_csv` has 49 parameters. You'll use about 10 of them regularly: `sep`, `usecols`, `dtype`, `index_col`, `na_values`, `parse_dates`, `nrows`, `chunksize`, `encoding`, `on_bad_lines`. The rest exist for messy real-world files. Every one of them is shown below on small inline CSV strings built from the ticket data, so you can see exactly what it changes.
""",
    params={
        "filepath_or_buffer": "path, URL, or file-like object (`StringIO`, open file)",
        "sep": "field separator; `None` = sniff it (python engine); regex allowed",
        "delimiter": "alias of `sep`; don't pass both",
        "header": "row number(s) holding column names; `None` = no header row",
        "names": "column names to use (replaces/creates the header)",
        "index_col": "column(s) to use as the row index; `False` = never use the first column",
        "usecols": "read only these columns (list or callable)",
        "dtype": "force column types, e.g. `{'tokens': 'int32'}`",
        "engine": "`'c'` (default, fast) · `'python'` (most features) · `'pyarrow'` (fastest, multithreaded)",
        "converters": "`{col: function}` applied to each raw string",
        "true_values": "extra strings to read as `True`",
        "false_values": "extra strings to read as `False`",
        "skipinitialspace": "strip spaces right after the separator",
        "skiprows": "row numbers (or count, or callable) to skip at the top",
        "skipfooter": "number of lines to drop at the end (python engine)",
        "nrows": "read only the first n data rows",
        "na_values": "extra strings to treat as NaN (global or per column)",
        "keep_default_na": "keep the built-in NaN strings (`''`, `'NA'`, `'null'`, …)",
        "na_filter": "`False` = don't detect NaN at all (faster on clean files)",
        "skip_blank_lines": "skip empty lines instead of making all-NaN rows",
        "parse_dates": "columns to parse as datetimes",
        "date_format": "explicit format for `parse_dates` (e.g. `'%d/%m/%Y'`)",
        "dayfirst": "read `01/02` as 1 February",
        "cache_dates": "cache repeated date strings while parsing (speed)",
        "iterator": "return a reader you call `.get_chunk(n)` on",
        "chunksize": "return a reader yielding DataFrames of this many rows",
        "compression": "`'infer'` from extension, or `'gzip'`, `'zip'`, `'zstd'`, …",
        "thousands": "thousands separator in numbers (`','` → `1,234`)",
        "decimal": "decimal point character (`','` for European files)",
        "lineterminator": "single character that ends a line (C engine)",
        "quotechar": "character that wraps fields containing the separator",
        "quoting": "`csv.QUOTE_*` constant controlling quote handling",
        "doublequote": "`\"\"` inside a quoted field means one `\"`",
        "escapechar": "character that escapes the next one (e.g. `\\\\`)",
        "comment": "ignore the rest of a line after this character",
        "encoding": "text encoding (`'utf-8'`, `'utf-8-sig'`, `'latin-1'`, …)",
        "encoding_errors": "what to do with undecodable bytes (`'strict'`, `'replace'`, `'ignore'`)",
        "dialect": "a `csv.Dialect` bundling sep/quote settings",
        "on_bad_lines": "rows with too many fields: `'error'`, `'warn'`, `'skip'`, or a callable",
        "low_memory": "parse in internal chunks (less RAM, possible mixed-type columns)",
        "memory_map": "memory-map the file instead of reading it (local files)",
        "float_precision": "**deprecated in 3.1** — all modes use the same converter; omit it",
        "storage_options": "credentials/options for remote storage (S3, GCS, HTTP headers)",
        "dtype_backend": "`'numpy_nullable'` or `'pyarrow'` dtypes for all columns",
    },
    sections=[
        S("filepath_or_buffer — where the data comes from", ["filepath_or_buffer"],
          md("A path, a URL, or anything with a `.read()` method. `StringIO` is handy for tests and for the small examples in this file."),
          py("pd.read_csv('tickets.csv').shape"),
          py('''
from io import StringIO
raw = "ticket_id,gold,pred\\nT001,billing,billing\\nT006,billing,delivery\\n"
pd.read_csv(StringIO(raw))
'''),
          md("URLs work the same way (`http`, `https`, `s3://`, `gs://` …):"),
          norun('pd.read_csv("https://huggingface.co/datasets/<user>/<repo>/resolve/main/golden.csv")'),
          ),
        S("sep / delimiter — the field separator", ["sep", "delimiter"],
          md("Default is `,`. `delimiter` is just an alias: pass one of them, never both."),
          py('''
raw = "ticket_id|lang|pred\\nT002|banglish|delivery\\nT004|en|technical\\n"
pd.read_csv(StringIO(raw), sep="|")
'''),
          md("Tab-separated (`.tsv`) files use `sep='\\t'`. `delimiter` does the same job:"),
          py('''
raw = "ticket_id\\tconfidence\\nT001\\t0.92\\nT002\\t0.81\\n"
pd.read_csv(StringIO(raw), delimiter="\\t")
'''),
          md("A separator longer than one character is treated as a **regex** (python engine). Here it handles ` | ` with uneven spaces:"),
          py('''
raw = "ticket_id | pred\\nT001 |billing\\nT002|  delivery\\n"
pd.read_csv(StringIO(raw), sep=r"\\s*\\|\\s*", engine="python")
'''),
          md("`sep=None` asks the python engine to **sniff** the separator:"),
          py('''
raw = "ticket_id;pred;confidence\\nT001;billing;0.92\\nT006;delivery;0.55\\n"
pd.read_csv(StringIO(raw), sep=None, engine="python")
'''),
          py('pd.read_csv(StringIO(raw), sep=";", delimiter=";")'),
          ),
        S("header / names — where column names come from", ["header", "names"],
          md("`header='infer'` (default) means row 0 holds the names, unless you pass `names`. Then the file is assumed to have no header."),
          py('''
raw = "T001,billing,0.92\\nT006,delivery,0.55\\n"       # no header row
pd.read_csv(StringIO(raw), header=None)
'''),
          py('pd.read_csv(StringIO(raw), names=["ticket_id", "pred", "confidence"])'),
          md("Some exports put junk above the real header. `header=1` uses the second line as the names:"),
          py('''
raw = "exported 2026-11-10 by TicketTagger\\nticket_id,pred\\nT001,billing\\nT002,delivery\\n"
pd.read_csv(StringIO(raw), header=1)
'''),
          md("If the file *has* a header but you want your own names, pass both. `header=0` says \"row 0 is a header, replace it\":"),
          py('''
raw = "id,p\\nT001,billing\\n"
pd.read_csv(StringIO(raw), header=0, names=["ticket_id", "pred"])
'''),
          md("A list such as `header=[0, 1]` builds MultiIndex columns from two header rows:"),
          py('''
raw = "model,tfidf,llm\\nmetric,acc,acc\\nrun1,0.67,0.82\\n"
pd.read_csv(StringIO(raw), header=[0, 1], index_col=0)
'''),
          ),
        S("index_col — use a column as the row index", ["index_col"],
          py("pd.read_csv('tickets.csv', index_col='ticket_id').iloc[:3, :4]"),
          md("`index_col=0` uses the first column by position. `index_col=False` stops pandas using the first column as the index when every data row has one extra trailing separator:"),
          py('''
raw = "ticket_id,pred\\nT001,billing,\\nT002,delivery,\\n"   # trailing commas
print(pd.read_csv(StringIO(raw)))
print(pd.read_csv(StringIO(raw), index_col=False))
'''),
          ),
        S("usecols — read only some columns", ["usecols"],
          md("On wide files this saves both memory and time, because the other columns are never parsed."),
          py("pd.read_csv('tickets.csv', usecols=['ticket_id', 'gold', 'pred']).head(3)"),
          md("A callable receives each column name and returns `True` to keep it:"),
          py("pd.read_csv('tickets.csv', usecols=lambda c: c in {'ticket_id', 'model'} or c.endswith('_ms')).head(3)"),
          md("The output keeps the **file's** column order, not the order of your list."),
          ),
        S("dtype — force column types", ["dtype"],
          md("Without `dtype`, pandas guesses. Forcing types saves memory and stops surprises, for example IDs like `00123` losing their zeros."),
          py("pd.read_csv('tickets.csv').dtypes[['tokens', 'latency_ms', 'model']]"),
          py('''
t = pd.read_csv("tickets.csv", dtype={"tokens": "int32", "latency_ms": "Float64", "model": "category"})
t.dtypes[["tokens", "latency_ms", "model"]]
'''),
          md("`Float64` (capital F) is the nullable float: the missing latency shows as `<NA>`, not `NaN`:"),
          py('t["latency_ms"].iloc[20:23]'),
          md("Leading zeros survive only if the column is read as a string:"),
          py('''
raw = "order_id,amount\\n00123,500\\n00456,250\\n"
print(pd.read_csv(StringIO(raw)))
print(pd.read_csv(StringIO(raw), dtype={"order_id": "str"}))
'''),
          ),
        S("engine — which parser runs", ["engine"],
          md("""
| Engine | Speed | Notes |
|---|---|---|
| `'c'` (default) | fast | supports almost everything |
| `'python'` | slow | needed for regex `sep`, `sep=None`, `skipfooter`, callable `on_bad_lines` |
| `'pyarrow'` | fastest, multithreaded | some options are not supported |
"""),
          py("pd.read_csv('tickets.csv', engine='pyarrow').shape"),
          md("Unsupported options fail loudly with `pyarrow`:"),
          py("pd.read_csv('tickets.csv', engine='pyarrow', skipfooter=1)"),
          ),
        S("converters — run a function on each raw value", ["converters"],
          md("Each function receives the **raw string** of one cell. Here the pipe-separated tags become real Python lists (empty cells arrive as `''`):"),
          py('''
t = pd.read_csv("tickets.csv", converters={"tags": lambda s: s.split("|") if s else []})
t[["ticket_id", "tags"]].head(4)
'''),
          py('type(t.loc[0, "tags"]), t.loc[0, "tags"]'),
          md("If you set both `dtype` and `converters` for the same column, the converter wins and pandas warns."),
          ),
        S("true_values / false_values — custom booleans", ["true_values", "false_values"],
          md("Human-reviewed exports often use `yes`/`no` or `Y`/`N`."),
          py('''
raw = "ticket_id,reviewed\\nT001,yes\\nT006,no\\nT011,yes\\n"
print(pd.read_csv(StringIO(raw)).dtypes["reviewed"])
pd.read_csv(StringIO(raw), true_values=["yes"], false_values=["no"])
'''),
          md("A column becomes `bool` only when **every** value matches one of the two lists."),
          ),
        S("skipinitialspace — spaces after the separator", ["skipinitialspace"],
          py('''
raw = "ticket_id, pred\\nT001, billing\\nT002, delivery\\n"
print(pd.read_csv(StringIO(raw)).columns.tolist())
print(pd.read_csv(StringIO(raw), skipinitialspace=True).columns.tolist())
'''),
          md("Without it, the column is literally named `' pred'` with a leading space, and `df['pred']` raises `KeyError`."),
          ),
        S("skiprows / skipfooter / nrows — read part of the file", ["skiprows", "skipfooter", "nrows"],
          md("`nrows` reads only the first n **data** rows. It's a quick way to peek at a huge file:"),
          py("pd.read_csv('tickets.csv', nrows=3)[['ticket_id', 'gold']]"),
          md("`skiprows` takes an int (skip that many lines at the top, header included), a list of line numbers (0 = header line), or a callable:"),
          py("pd.read_csv('tickets.csv', skiprows=[1, 2, 3], nrows=3)[['ticket_id', 'gold']]"),
          md("The callable gets the line number. This keeps the header and every 8th row: a cheap systematic sample of a big file."),
          py("pd.read_csv('tickets.csv', skiprows=lambda i: i > 0 and i % 8 != 0)[['ticket_id', 'gold']]"),
          md("`skipfooter` drops lines at the end, such as totals rows. It needs `engine='python'`:"),
          py('''
raw = "model,correct\\ntfidf,10\\nllm,14\\nTOTAL,24\\n"
pd.read_csv(StringIO(raw), skipfooter=1, engine="python")
'''),
          ),
        S("na_values / keep_default_na / na_filter — what counts as missing", ["na_values", "keep_default_na", "na_filter"],
          md("By default `''`, `NA`, `N/A`, `NaN`, `null`, `None` and a few others become NaN. Labelling tools invent their own markers:"),
          py('''
raw = "ticket_id,gold\\nT001,billing\\nT025,-\\nT030,unlabeled\\nT031,NA\\n"
pd.read_csv(StringIO(raw), na_values=["-", "unlabeled"])
'''),
          md("A dict applies markers per column only:"),
          py('pd.read_csv(StringIO(raw), na_values={"gold": ["-"]})'),
          md("`keep_default_na=False` turns off the built-in list. Now the literal string `NA` stays text (useful if `NA` means \"North America\"), and only your markers count:"),
          py('pd.read_csv(StringIO(raw), keep_default_na=False, na_values=["-"])'),
          md("`na_filter=False` disables missing-value detection entirely. It's faster on files you know are complete, but empty cells become `''`:"),
          py('pd.read_csv("tickets.csv", na_filter=False).loc[25:26, ["ticket_id", "gold"]]'),
          ),
        S("skip_blank_lines — empty lines", ["skip_blank_lines"],
          py('''
raw = "ticket_id,pred\\nT001,billing\\n\\nT002,delivery\\n"
print(pd.read_csv(StringIO(raw)))
print(pd.read_csv(StringIO(raw), skip_blank_lines=False))
'''),
          ),
        S("parse_dates / date_format / dayfirst / cache_dates — dates", ["parse_dates", "date_format", "dayfirst", "cache_dates"],
          md("Without `parse_dates`, `created_at` is plain text (`str`), so you can't do `.dt.hour` or resample on it."),
          py('''
t = pd.read_csv("tickets.csv", parse_dates=["created_at"])
print(t["created_at"].dtype)
t["created_at"].dt.day_name().head(3)
'''),
          md("`date_format` gives the exact format. That's faster and unambiguous, and in pandas 3 it's the way to handle non-ISO dates:"),
          py('''
raw = "ticket_id,created\\nT001,01/11/2026\\nT002,13/11/2026\\n"
pd.read_csv(StringIO(raw), parse_dates=["created"], date_format="%d/%m/%Y")
'''),
          md("`dayfirst=True` reads `01/11/2026` as 1 November instead of 11 January:"),
          py('''
raw = "ticket_id,created\\nT001,01/11/2026\\nT002,02/11/2026\\n"
print(pd.read_csv(StringIO(raw), parse_dates=["created"])["created"].tolist())
print(pd.read_csv(StringIO(raw), parse_dates=["created"], dayfirst=True)["created"].tolist())
'''),
          md("`cache_dates=True` (default) converts each unique date string once and reuses the result. It's a big win on log files where the same timestamps repeat; turning it off only costs speed:"),
          py('pd.read_csv("tickets.csv", parse_dates=["created_at"], cache_dates=False)["created_at"].dtype'),
          ),
        S("iterator / chunksize — files bigger than RAM", ["iterator", "chunksize"],
          md("With `chunksize`, you get a reader that yields DataFrames. Aggregate as you go and never hold the whole file in memory. This is how you'd sum tokens over a 20 GB log:"),
          py('''
total_tokens, n_rows = 0, 0
with pd.read_csv("tickets.csv", chunksize=10) as reader:
    for chunk in reader:
        total_tokens += chunk["tokens"].sum()
        n_rows += len(chunk)
print(n_rows, total_tokens)
'''),
          md("`iterator=True` returns the same kind of reader, but you pull chunks of any size yourself:"),
          py('''
reader = pd.read_csv("tickets.csv", iterator=True)
first = reader.get_chunk(2)
nxt = reader.get_chunk(3)
reader.close()
print(first[["ticket_id"]].T)
print(nxt[["ticket_id"]].T)
'''),
          ),
        S("compression — compressed files", ["compression"],
          md("`'infer'` (default) picks the codec from the extension (`.gz`, `.bz2`, `.zip`, `.xz`, `.zst`, `.tar`)."),
          py('''
pd.read_csv("tickets.csv").to_csv("tickets.csv.gz", index=False)
pd.read_csv("tickets.csv.gz").shape
'''),
          md("If the extension is misleading, name the codec:"),
          py('''
import shutil
shutil.copy("tickets.csv.gz", "tickets.data")
pd.read_csv("tickets.data", compression="gzip").shape
'''),
          ),
        S("thousands / decimal — number formats", ["thousands", "decimal"],
          md("Cost exports from some tools write `1,234.5`; European tools write `1.234,5`."),
          py('''
raw = "model,tokens\\ntfidf,0\\nllm,\\"4,128\\"\\n"
print(pd.read_csv(StringIO(raw)).dtypes["tokens"])
pd.read_csv(StringIO(raw), thousands=",")
'''),
          py('''
raw = "model;cost_eur\\nllm;1.234,50\\ntfidf;0,00\\n"
pd.read_csv(StringIO(raw), sep=";", thousands=".", decimal=",")
'''),
          ),
        S("lineterminator — unusual line endings", ["lineterminator"],
          md("Rarely needed. `\\r\\n` (Windows) is already handled. Use it only when a system writes a custom single-character row terminator (C engine only):"),
          py('''
raw = "ticket_id,pred~T001,billing~T002,delivery~"
pd.read_csv(StringIO(raw), lineterminator="~")
'''),
          ),
        S("quotechar / quoting / doublequote / escapechar — commas and quotes inside text", ["quotechar", "quoting", "doublequote", "escapechar"],
          md("Ticket text often contains commas. A proper CSV wraps such fields in quotes, and a quote inside a quoted field is doubled (`\"\"`). That's `doublequote=True`, the default:"),
          py('''
raw = 'ticket_id,text\\nT014,"product vul ashche, change korbo"\\nT099,"He said ""refund now"""\\n'
pd.read_csv(StringIO(raw))
'''),
          md("Some systems quote with `'` instead (`quotechar`):"),
          py('''
raw = "ticket_id,text\\nT014,'product vul ashche, change korbo'\\n"
pd.read_csv(StringIO(raw), quotechar="'")
'''),
          md("Others escape quotes with a backslash instead of doubling them. Then you need `doublequote=False` plus `escapechar`:"),
          py('''
raw = 'ticket_id,text\\nT099,"He said \\\\"refund now\\\\""\\n'
pd.read_csv(StringIO(raw), doublequote=False, escapechar="\\\\")
'''),
          md("`quoting` takes a `csv` module constant. `csv.QUOTE_NONE` means quotes are ordinary characters and stay in the data:"),
          py('''
import csv
raw = 'ticket_id,text\\nT001,"Refund not received"\\n'
pd.read_csv(StringIO(raw), quoting=csv.QUOTE_NONE)
'''),
          ),
        S("comment — ignore annotations", ["comment"],
          md("Hand-made golden sets often carry notes. Everything after the comment character is ignored, and lines that start with it are skipped:"),
          py('''
raw = "# golden set v3, labelled by Abdullah\\nticket_id,gold\\nT001,billing   # checked twice\\nT006,billing\\n"
pd.read_csv(StringIO(raw), comment="#", skipinitialspace=True)
'''),
          md("Note the value `'billing   '` keeps its trailing spaces before `#`. Clean them with `.str.strip()`."),
          ),
        S("encoding / encoding_errors — bytes → text", ["encoding", "encoding_errors"],
          md("The default is UTF-8. Excel's \"CSV UTF-8\" adds a BOM, which ends up glued to the first column name. `utf-8-sig` removes it:"),
          py('''
with open("bom.csv", "w", encoding="utf-8-sig") as f:
    f.write("ticket_id,pred\\nT001,billing\\n")
print(pd.read_csv("bom.csv").columns.tolist())
print(pd.read_csv("bom.csv", encoding="utf-8-sig").columns.tolist())
'''),
          md("A file in another encoding fails as UTF-8. `encoding_errors='replace'` loads it anyway and marks the bad bytes with `�`. That's useful to locate them; `encoding='latin-1'` would read it correctly:"),
          py('''
with open("latin.csv", "wb") as f:
    f.write("ticket_id,text\\nT900,café closed\\n".encode("latin-1"))
print(pd.read_csv("latin.csv"))
'''),
          py('''
print(pd.read_csv("latin.csv", encoding_errors="replace"))
print(pd.read_csv("latin.csv", encoding="latin-1"))
'''),
          md("Bangla text in UTF-8 needs nothing special: the default encoding handles it."),
          ),
        S("dialect — bundled CSV settings", ["dialect"],
          md("A `csv.Dialect` sets the separator, quote character and so on in one object. The dialect's settings take priority over `sep`/`quotechar` passed alongside it."),
          py('''
import csv
raw = "ticket_id\\tpred\\nT001\\tbilling\\n"
pd.read_csv(StringIO(raw), dialect=csv.excel_tab)
'''),
          ),
        S("on_bad_lines — rows with too many fields", ["on_bad_lines"],
          md("This is common with text from LLM outputs that contains unquoted commas."),
          py('''
raw = "ticket_id,pred\\nT001,billing\\nT014,billing,EXTRA\\nT002,delivery\\n"
pd.read_csv(StringIO(raw))                                # 'error' (default)
'''),
          py('pd.read_csv(StringIO(raw), on_bad_lines="skip")'),
          py('pd.read_csv(StringIO(raw), on_bad_lines="warn")'),
          md("A callable (python engine) receives the split fields and returns a fixed list, or `None` to drop the row. Here the extra fields are joined back into the last column:"),
          py('pd.read_csv(StringIO(raw), on_bad_lines=lambda f: [f[0], ",".join(f[1:])], engine="python")'),
          md("Rows with **too few** fields are not \"bad\": the missing cells just become NaN."),
          ),
        S("low_memory / memory_map / float_precision — performance knobs", ["low_memory", "memory_map", "float_precision"],
          md("""
- **`low_memory=True`** (default): the C engine parses in internal chunks. If one column holds numbers in early rows and text later, chunks can disagree, and you get a `DtypeWarning` plus a mixed-type column. The real fix is `dtype=...`; `low_memory=False` parses the whole column at once.
- **`memory_map=True`**: maps a local file into memory instead of reading it through Python I/O. It can help on large local files and has no effect on results.
- **`float_precision`**: **deprecated in pandas 3.1.** All modes now use the same float converter, so the three settings give identical results (see below). Just don't pass it.
"""),
          py('''
raw = "x\\n0.30000000000000004\\n"
for fp in [None, "legacy", "round_trip"]:
    print(fp, repr(pd.read_csv(StringIO(raw), float_precision=fp)["x"][0]))
'''),
          py('pd.read_csv("tickets.csv", low_memory=False, memory_map=True).shape'),
          ),
        S("storage_options — remote storage", ["storage_options"],
          md("This is a dict passed to `fsspec` for remote paths: credentials for `s3://`, extra HTTP headers for `https://`. It doesn't apply to local files. It needs the matching package (`s3fs`, `gcsfs`) and network access, so it isn't run here:"),
          norun('''
pd.read_csv("s3://my-bucket/golden.csv",
            storage_options={"key": "...", "secret": "...", "client_kwargs": {"endpoint_url": "http://localhost:9000"}})
pd.read_csv("https://example.com/data.csv", storage_options={"User-Agent": "tickettagger/0.1"})
'''),
          ),
        S("dtype_backend — nullable or Arrow dtypes everywhere", ["dtype_backend"],
          md("`'numpy_nullable'` gives types that can hold missing values: `tokens` becomes the nullable `Int64`, and `latency_ms` becomes the nullable `Float64` (its missing value shows as `<NA>` instead of `NaN`). `'pyarrow'` uses Arrow types, which are faster and lighter for strings."),
          py('pd.read_csv("tickets.csv", dtype_backend="numpy_nullable").dtypes[["tokens", "latency_ms", "gold"]]'),
          py('pd.read_csv("tickets.csv", dtype_backend="pyarrow").dtypes[["tokens", "latency_ms", "gold"]]'),
          ),
    ],
    gotchas=[
        "In pandas 3, text columns load as the `str` dtype (Arrow-backed when `pyarrow` is installed), not `object`. `df.dtypes` shows `str`.",
        "An integer column with any missing cell is read as `float64` (`latency_ms` here). Use `dtype={'col': 'Int64'}` or `dtype_backend='numpy_nullable'` to keep integers.",
        "Always check `df.shape` and `df.dtypes` after loading. Most silent bugs (a wrong separator, a lost header, numbers read as text) show up there.",
        "For anything larger than about 1 GB, think about `usecols` + `dtype` + `chunksize`, or Parquet/DuckDB (S32).",
    ],
)

# ============================================================== read_json
read_json = dict(
    slug="read_json", file="02_read_json", tier="daily", title="pandas.read_json", obj=pd.read_json,
    url=DOC + "pandas.read_json.html",
    what="Reads JSON or **JSON Lines** (one JSON object per line, `.jsonl`) into a DataFrame or Series.",
    ladder="JSONL is the default format for LLM eval sets, model outputs, judge results, fine-tuning data (S35 SFT, S40 DPO pairs) and logged traces. Expect to read `.jsonl` more often than plain JSON.",
    returns="`DataFrame` (or `Series` with `typ='series'`); a `JsonReader` when `chunksize` is set.",
    intro="""
The examples write a few small JSON/JSONL files from the ticket table first, so every orientation can be shown on the same data.

```text
orient  | JSON shape
--------|-------------------------------------------------------------
records | [{"ticket_id":"T001","pred":"billing"}, ...]
columns | {"ticket_id":{"0":"T001",...}, "pred":{...}}   (DataFrame default)
index   | {"0":{"ticket_id":"T001","pred":"billing"}, ...}
split   | {"columns":[...], "index":[...], "data":[[...], ...]}
values  | [["T001","billing"], ...]
table   | {"schema":{...}, "data":[...]}   (keeps dtypes)
```
""",
    params={
        "path_or_buf": "path, URL or file-like object (a literal JSON string must be wrapped in `StringIO`)",
        "orient": "shape of the JSON (`'records'`, `'columns'`, `'index'`, `'split'`, `'values'`, `'table'`)",
        "typ": "`'frame'` or `'series'`",
        "dtype": "`True` = infer types, `False` = don't, or a `{col: dtype}` dict",
        "convert_axes": "try to convert index/column labels to proper types",
        "convert_dates": "**deprecated in 3.1** — parse date-like columns; use `pd.to_datetime` after reading",
        "keep_default_dates": "**deprecated in 3.1** — auto-parse date-named columns (`*_at`, `*_time`, …)",
        "precise_float": "use the slower, exact float decoder",
        "date_unit": "unit of numeric timestamps (`'s'`, `'ms'`, `'us'`, `'ns'`)",
        "encoding": "text encoding (default UTF-8)",
        "encoding_errors": "how to handle undecodable bytes",
        "lines": "`True` = JSON Lines (one object per line)",
        "chunksize": "with `lines=True`, return a reader yielding DataFrames of this many rows",
        "compression": "`'infer'` from extension or an explicit codec",
        "nrows": "with `lines=True`, read only the first n lines",
        "storage_options": "options for remote storage (S3, HTTP headers…)",
        "dtype_backend": "`'numpy_nullable'` or `'pyarrow'` dtypes",
        "engine": "`'ujson'` (default) or `'pyarrow'` (JSON Lines only)",
    },
    sections=[
        S("path_or_buf / lines — JSON vs JSON Lines", ["path_or_buf", "lines"],
          md("First, write the ticket table as JSONL, the way an eval harness saves predictions:"),
          py('''
small = df[["ticket_id", "lang", "gold", "pred", "confidence"]].head(4)
small.to_json("preds.jsonl", orient="records", lines=True)
print(open("preds.jsonl").read())
'''),
          py('pd.read_json("preds.jsonl", lines=True)'),
          md("Without `lines=True`, a JSONL file is **not** valid JSON:"),
          py('pd.read_json("preds.jsonl")'),
          md("Literal JSON strings must be wrapped in `StringIO`. Passing a raw string is treated as a path:"),
          py('''
from io import StringIO
pd.read_json(StringIO('[{"ticket_id":"T001","pred":"billing"},{"ticket_id":"T002","pred":"delivery"}]'))
'''),
          ),
        S("orient — the JSON shape", ["orient"],
          md("Write the same 3 rows in each orientation, then read each one back with the matching `orient`:"),
          py('''
s = df[["ticket_id", "pred"]].head(3)
for o in ["records", "columns", "index", "split", "values"]:
    print(f"{o:8}", s.to_json(orient=o))
'''),
          py('pd.read_json(StringIO(s.to_json(orient="split")), orient="split")'),
          py('pd.read_json(StringIO(s.to_json(orient="index")), orient="index")'),
          md("`values` has no column names, so you get 0, 1, …:"),
          py('pd.read_json(StringIO(s.to_json(orient="values")), orient="values")'),
          md("A mismatched `orient` gives a wrong shape or an error, so always match the writer:"),
          py('pd.read_json(StringIO(s.to_json(orient="records")), orient="split")'),
          ),
        S("typ — DataFrame or Series", ["typ"],
          py('''
counts = df["pred"].value_counts()
txt = counts.to_json()
print(txt)
pd.read_json(StringIO(txt), typ="series")
'''),
          ),
        S("dtype — type inference", ["dtype"],
          md("By default pandas infers types. That can bite with IDs that look numeric:"),
          py('''
raw = '[{"order_id":"00123","amount":"500"},{"order_id":"00456","amount":"250"}]'
print(pd.read_json(StringIO(raw)).dtypes)
print(pd.read_json(StringIO(raw)))
'''),
          py('''
print(pd.read_json(StringIO(raw), dtype=False))
print(pd.read_json(StringIO(raw), dtype={"order_id": "str", "amount": "int64"}).dtypes)
'''),
          ),
        S("convert_axes — index and column label types", ["convert_axes"],
          md("With `orient='index'` the row labels come from JSON object keys, which are always strings. `convert_axes=True` (the default here) turns `\"0\"`, `\"1\"` back into integers:"),
          py('''
j = s.to_json(orient="index")
print(pd.read_json(StringIO(j), orient="index").index)
print(pd.read_json(StringIO(j), orient="index", convert_axes=False).index)
'''),
          ),
        S("convert_dates / keep_default_dates / date_unit — dates", ["convert_dates", "keep_default_dates", "date_unit"],
          md("""JSON has no date type. pandas parses a column as dates when `convert_dates` lists it, or when `keep_default_dates=True` and the name looks like a date: it ends in `_at` or `_time`, starts with `timestamp`, or is `modified`/`date`/`datetime`. `created_at` qualifies.

**Both `convert_dates` and `keep_default_dates` are deprecated in pandas 3.1.** The recommended replacement is `dtype=False` (no guessing), then `pd.to_datetime()` on the columns you want (file 42). They still work, and the warnings below show it:"""),
          py('''
df[["ticket_id", "created_at"]].head(2).to_json("dates.jsonl", orient="records", lines=True)
print(pd.read_json("dates.jsonl", lines=True).dtypes)
print(pd.read_json("dates.jsonl", lines=True, keep_default_dates=False).dtypes)
'''),
          md("`convert_dates=False` turns the feature off; a list parses exactly those columns:"),
          py('''
raw = '[{"id":"T001","when":"2026-11-01 09:12"}]'
print(pd.read_json(StringIO(raw)).dtypes["when"])
print(pd.read_json(StringIO(raw), convert_dates=["when"]).dtypes["when"])
'''),
          md("Numeric epoch timestamps need the right `date_unit`. Here they're in **seconds**. The future-proof way is `pd.to_datetime(col, unit='s')`:"),
          py('''
raw = '[{"id":"T001","created_at":1793524320}]'
print(pd.read_json(StringIO(raw), date_unit="s"))
'''),
          ),
        S("precise_float — exact float decoding", ["precise_float"],
          md("The default decoder is fast but can differ from Python's `float()` in the last digit for some values. `precise_float=True` uses exact decoding. It matters when you compare logprobs or scores bit-for-bit:"),
          py('''
raw = '[{"logprob": -0.1234567890123456789}]'
print(repr(pd.read_json(StringIO(raw))["logprob"][0]))
print(repr(pd.read_json(StringIO(raw), precise_float=True)["logprob"][0]))
'''),
          ),
        S("encoding / encoding_errors — bytes → text", ["encoding", "encoding_errors"],
          py('''
with open("latin.jsonl", "wb") as f:
    f.write('{"ticket_id":"T900","text":"café closed"}\\n'.encode("latin-1"))
print(pd.read_json("latin.jsonl", lines=True, encoding="latin-1"))
print(pd.read_json("latin.jsonl", lines=True, encoding_errors="replace"))
'''),
          ),
        S("chunksize / nrows — big JSONL files", ["chunksize", "nrows"],
          md("Both need `lines=True`. `nrows` peeks at the start; `chunksize` streams the whole file in pieces:"),
          py('''
df.to_json("all.jsonl", orient="records", lines=True)
pd.read_json("all.jsonl", lines=True, nrows=2)[["ticket_id", "pred"]]
'''),
          py('''
correct = total = 0
with pd.read_json("all.jsonl", lines=True, chunksize=10) as reader:
    for chunk in reader:
        correct += (chunk["gold"] == chunk["pred"]).sum()
        total += len(chunk)
print(f"{correct}/{total} correct")
'''),
          ),
        S("compression — compressed JSONL", ["compression"],
          py('''
df.to_json("all.jsonl.gz", orient="records", lines=True)       # gzip inferred from .gz
pd.read_json("all.jsonl.gz", lines=True).shape
'''),
          py('pd.read_json("all.jsonl.gz", lines=True, compression="gzip").shape'),
          ),
        S("storage_options — remote files", ["storage_options"],
          md("Same idea as in `read_csv`: options for `fsspec` (credentials, headers). Not run here, because it needs network access:"),
          norun('pd.read_json("s3://evals/run-42/preds.jsonl", lines=True, storage_options={"anon": False})'),
          ),
        S("dtype_backend — nullable or Arrow dtypes", ["dtype_backend"],
          py('pd.read_json("all.jsonl", lines=True, dtype_backend="numpy_nullable").dtypes[["latency_ms", "tokens", "gold"]]'),
          py('pd.read_json("all.jsonl", lines=True, dtype_backend="pyarrow").dtypes[["latency_ms", "tokens", "gold"]]'),
          ),
        S("engine — ujson or pyarrow", ["engine"],
          md("`engine='pyarrow'` only works with `lines=True` and a path. It's much faster on large JSONL, but it doesn't support most of the other options:"),
          py('pd.read_json("all.jsonl", lines=True, engine="pyarrow").shape'),
          py('pd.read_json("all.jsonl", engine="pyarrow")'),
          ),
    ],
    gotchas=[
        "For nested JSON (API responses, `usage: {prompt_tokens: …}`), `read_json` leaves dicts inside cells. Use `pd.json_normalize` (file 41) to flatten them.",
        "Large integer IDs (> 2^53) can lose precision when JSON numbers go through floats. Store IDs as strings.",
        "Hugging Face datasets: `datasets.load_dataset(...).to_pandas()` is often easier than reading the raw files.",
    ],
)

# ============================================================== to_csv
to_csv = dict(
    slug="to_csv", file="03_to_csv", tier="daily", title="DataFrame.to_csv", obj=pd.DataFrame.to_csv,
    url=DOC + "pandas.DataFrame.to_csv.html",
    what="Writes a DataFrame to a CSV file, or returns the CSV text if you give no path.",
    ladder="Saving golden sets, eval results and error-analysis sheets (S1, S5, S11, S17), and exporting tables someone will open in Excel.",
    returns="`None` when writing to a path/buffer; the CSV as a `str` when `path_or_buf=None`.",
    params={
        "path_or_buf": "file path or buffer; `None` returns the CSV string",
        "sep": "field separator",
        "na_rep": "string written for missing values",
        "float_format": "format for floats: `'%.3f'`, a format string, or a callable",
        "columns": "subset/order of columns to write",
        "header": "write column names (`True`), skip them (`False`), or a list of aliases",
        "index": "write the row index as the first column",
        "index_label": "column name for the index",
        "mode": "`'w'` overwrite, `'a'` append, `'x'` fail if the file exists",
        "encoding": "text encoding (`'utf-8-sig'` for Excel)",
        "compression": "`'infer'` from extension, or a codec / dict",
        "quoting": "`csv.QUOTE_*` constant",
        "quotechar": "character used to quote fields",
        "lineterminator": "line ending (default `os.linesep`)",
        "chunksize": "rows written per batch",
        "date_format": "format for datetime values",
        "doublequote": "escape `\"` inside a field as `\"\"`",
        "escapechar": "escape character when `doublequote=False`",
        "decimal": "decimal separator for floats",
        "errors": "how to handle encoding errors",
        "storage_options": "options for remote storage",
    },
    sections=[
        S("path_or_buf — file or string", ["path_or_buf"],
          md("With no path you get the CSV text back. That's handy for quick checks and tests:"),
          py('''
s = df[["ticket_id", "gold", "pred", "confidence"]].head(3)
print(s.to_csv())
'''),
          py('''
s.to_csv("out.csv")
print(open("out.csv").read())
'''),
          ),
        S("index / index_label — the row index", ["index", "index_label"],
          md("The most common mistake with `to_csv`: the default `index=True` writes the 0, 1, 2 … index as an unnamed first column. Read the file back and you get an `Unnamed: 0` column."),
          py('pd.read_csv("out.csv").columns.tolist()'),
          py('''
s.to_csv("out.csv", index=False)
pd.read_csv("out.csv").columns.tolist()
'''),
          md("Keep a *meaningful* index and name it:"),
          py('''
acc = (df["gold"] == df["pred"]).groupby(df["model"]).mean().round(3)
print(acc.to_csv(index_label="model_name"))
'''),
          ),
        S("sep / decimal — separator and decimal mark", ["sep", "decimal"],
          py('print(s.to_csv(sep="\\t", index=False))'),
          md("European Excel expects `;` and a decimal comma:"),
          py('print(s.to_csv(sep=";", decimal=",", index=False))'),
          ),
        S("na_rep — how missing values look", ["na_rep"],
          py('''
m = df.loc[[22, 26, 31], ["ticket_id", "gold", "latency_ms"]]
print(m.to_csv(index=False))
print(m.to_csv(index=False, na_rep="NA"))
'''),
          ),
        S("float_format — number formatting", ["float_format"],
          py('print(df[["ticket_id", "cost_usd"]].iloc[1:4].to_csv(index=False))'),
          py('print(df[["ticket_id", "cost_usd"]].iloc[1:4].to_csv(index=False, float_format="%.6f"))'),
          md("A callable gives full control. Note that it applies to **every** float column:"),
          py('print(df[["ticket_id", "confidence"]].head(3).to_csv(index=False, float_format=lambda x: f"{x:.0%}"))'),
          ),
        S("columns / header — what to write", ["columns", "header"],
          md("`columns` picks and orders columns. `header` can be `False`, or a list of new names written instead of the real ones:"),
          py('print(df.head(2).to_csv(columns=["pred", "ticket_id"], index=False))'),
          py('print(df.head(2).to_csv(columns=["ticket_id", "pred"], header=["id", "predicted_label"], index=False))'),
          py('print(df.head(2).to_csv(columns=["ticket_id", "pred"], header=False, index=False))'),
          ),
        S("mode — overwrite, append, or refuse", ["mode"],
          md("Appending is how you log results run by run. Write the header only the first time:"),
          py('''
run1 = pd.DataFrame({"run": [1], "model": ["tfidf"], "acc": [0.667]})
run2 = pd.DataFrame({"run": [2], "model": ["llm"], "acc": [0.824]})
run1.to_csv("runs.csv", index=False)                              # mode="w"
run2.to_csv("runs.csv", index=False, mode="a", header=False)
print(open("runs.csv").read())
'''),
          md("`mode='x'` refuses to overwrite an existing file, which protects a golden set:"),
          py('run1.to_csv("runs.csv", mode="x")'),
          ),
        S("encoding / errors — text encoding", ["encoding", "errors"],
          md("`utf-8-sig` adds a BOM, which makes Excel display Bangla (or any non-ASCII text) correctly:"),
          py('''
bn = pd.DataFrame({"ticket_id": ["T900"], "text": ["আমার পার্সেল আসেনি"]})
bn.to_csv("bn.csv", index=False, encoding="utf-8-sig")
open("bn.csv", "rb").read()[:12]
'''),
          md("`errors` controls what happens when a character can't be encoded in the chosen encoding:"),
          py('''
bn.to_csv("bn_ascii.csv", index=False, encoding="ascii", errors="replace")
print(open("bn_ascii.csv").read())
'''),
          py('bn.to_csv("bn_ascii.csv", index=False, encoding="ascii")'),
          ),
        S("compression — write compressed", ["compression"],
          py('''
import os
df.to_csv("t.csv", index=False)
df.to_csv("t.csv.gz", index=False)                     # inferred from extension
df.to_csv("t.zip", index=False, compression={"method": "zip", "archive_name": "tickets.csv"})
for f in ["t.csv", "t.csv.gz", "t.zip"]:
    print(f, os.path.getsize(f), "bytes")
'''),
          ),
        S("quoting / quotechar / doublequote / escapechar — quotes", ["quoting", "quotechar", "doublequote", "escapechar"],
          md("By default only fields that need it (commas, quotes, newlines) are quoted:"),
          py('''
q = pd.DataFrame({"ticket_id": ["T014", "T099"], "text": ["product vul ashche, change korbo", 'He said "refund now"']})
print(q.to_csv(index=False))
'''),
          py('''
import csv
print(q.to_csv(index=False, quoting=csv.QUOTE_ALL, quotechar="'"))
'''),
          md("`doublequote=False` needs an `escapechar`; otherwise pandas has no way to write the inner quote:"),
          py('print(q.to_csv(index=False, doublequote=False, escapechar="\\\\"))'),
          py('print(q.to_csv(index=False, doublequote=False))'),
          ),
        S("lineterminator — line endings", ["lineterminator"],
          py('repr(df[["ticket_id"]].head(2).to_csv(index=False, lineterminator="\\r\\n"))'),
          ),
        S("chunksize — write in batches", ["chunksize"],
          md("It doesn't change the file, only how many rows are formatted per batch. It can reduce peak memory on very large frames:"),
          py('''
df.to_csv("chunked.csv", index=False, chunksize=10)
pd.read_csv("chunked.csv").equals(df)
'''),
          ),
        S("date_format — datetime formatting", ["date_format"],
          py('''
d = df[["ticket_id"]].head(2).assign(created=pd.to_datetime(df["created_at"].head(2)))
print(d.to_csv(index=False))
print(d.to_csv(index=False, date_format="%d/%m/%Y %H:%M"))
'''),
          ),
        S("storage_options — remote storage", ["storage_options"],
          md("Options for `fsspec` when the path is remote. Not run here:"),
          norun('df.to_csv("s3://evals/run-42/results.csv", index=False, storage_options={"key": "...", "secret": "..."})'),
          ),
    ],
    gotchas=[
        "Almost always pass `index=False` unless the index carries meaning (then name it with `index_label`).",
        "CSV loses dtypes: dates, categories and lists come back as text. If you only read the file back in Python, prefer Parquet (file 40).",
        "List columns are written as their string form (`\"['refund', 'urgent']\"`). Join them first (`'|'.join`) or use JSONL.",
    ],
)

# ============================================================== to_json
to_json = dict(
    slug="to_json", file="04_to_json", tier="daily", title="DataFrame.to_json", obj=pd.DataFrame.to_json,
    url=DOC + "pandas.DataFrame.to_json.html",
    what="Writes a DataFrame as JSON or JSON Lines, to a file or as a string.",
    ladder="Saving predictions and judge outputs as `.jsonl` (S3, S11, S17), building SFT/DPO training files (S35, S40), and payloads for API tests.",
    returns="`None` when writing to a path; the JSON `str` when `path_or_buf=None`.",
    params={
        "path_or_buf": "file path or buffer; `None` returns the JSON string",
        "orient": "JSON shape: `'records'`, `'columns'` (default), `'index'`, `'split'`, `'values'`, `'table'`",
        "date_format": "`'epoch'` (numbers) or `'iso'` (ISO-8601 strings); pass it explicitly — the default will change to `'iso'`",
        "double_precision": "decimal places for floats (max 15)",
        "force_ascii": "escape non-ASCII characters as `\\uXXXX`",
        "date_unit": "time unit for dates: `'s'`, `'ms'`, `'us'`, `'ns'`",
        "default_handler": "function called for objects JSON can't encode",
        "lines": "write JSON Lines (requires `orient='records'`)",
        "compression": "`'infer'` from extension or an explicit codec",
        "index": "include the index (only for orients that allow it)",
        "indent": "pretty-print with this many spaces",
        "storage_options": "options for remote storage",
        "mode": "`'w'` overwrite or `'a'` append (append needs `lines=True`, `orient='records'`)",
    },
    sections=[
        S("path_or_buf / orient / lines — the shape you write", ["path_or_buf", "orient", "lines"],
          md("For eval sets and training data you want **JSONL**: `orient='records', lines=True`. It can be streamed, appended to and diffed, and every tool reads it."),
          py('''
s = df[["ticket_id", "gold", "pred", "confidence"]].head(3)
print(s.to_json(orient="records", lines=True))
'''),
          md("The other orientations, for comparison:"),
          py('''
for o in ["records", "columns", "index", "split", "values"]:
    print(f"{o:8}", s.head(2).to_json(orient=o))
'''),
          md("`table` adds a schema, so dtypes survive a round trip:"),
          py('print(s.head(1).to_json(orient="table"))'),
          md("`lines=True` with any orient other than `records` is an error:"),
          py('s.to_json(orient="columns", lines=True)'),
          py('''
s.to_json("preds.jsonl", orient="records", lines=True)
print(open("preds.jsonl").read())
'''),
          ),
        S("index — include the row index or not", ["index"],
          md("`index=False` is accepted with `split`, `table`, `records` and `values`. Only `split` and `table` would otherwise write the index (`records`/`values` never include it), so that's where it matters. It's handy when the index is just 0…n−1:"),
          py('print(s.head(2).to_json(orient="split", index=False))'),
          py('s.head(2).to_json(orient="columns", index=False)'),
          ),
        S("force_ascii — keep Bangla readable", ["force_ascii"],
          md("The default escapes every non-ASCII character. For Bangla data, set `force_ascii=False`, or your JSONL becomes unreadable:"),
          py('''
bn = pd.DataFrame({"ticket_id": ["T900"], "text": ["আমার পার্সেল আসেনি"]})
print(bn.to_json(orient="records"))
print(bn.to_json(orient="records", force_ascii=False))
'''),
          ),
        S("date_format / date_unit — how dates are written", ["date_format", "date_unit"],
          md("The default is still `'epoch'` (milliseconds since 1970), but pandas 3.1 warns that it will switch to `'iso'` strings. Pass `date_format` explicitly; `'iso'` is the readable, portable choice:"),
          py('''
d = df[["ticket_id"]].head(1).assign(created=pd.to_datetime(df["created_at"].head(1)))
print(d.to_json(orient="records"))                                   # epoch ms
print(d.to_json(orient="records", date_unit="s"))                    # epoch seconds
print(d.to_json(orient="records", date_format="iso"))                # ISO-8601
print(d.to_json(orient="records", date_format="iso", date_unit="s"))
'''),
          ),
        S("double_precision — float digits", ["double_precision"],
          py('''
c = df[["ticket_id", "cost_usd"]].iloc[[1]].assign(cost_usd=1/3)
print(c.to_json(orient="records"))
print(c.to_json(orient="records", double_precision=3))
'''),
          ),
        S("default_handler — objects JSON can't encode", ["default_handler"],
          md("Some objects (custom classes, `Decimal` …) have no JSON form. The handler turns them into something that does:"),
          py('''
from decimal import Decimal
x = pd.DataFrame({"ticket_id": ["T001"], "price": [Decimal("12.50")]})
print(x.to_json(orient="records"))
print(x.to_json(orient="records", default_handler=str))
'''),
          ),
        S("indent — pretty printing", ["indent"],
          md("Use it for config-like files a human will read. Never use it for JSONL, where each record must stay on one line:"),
          py('print(s.head(1).to_json(orient="records", indent=2))'),
          ),
        S("mode — append to a JSONL log", ["mode"],
          md("Appending lets an eval harness add each new result without rewriting the file:"),
          py('''
s.head(1).to_json("log.jsonl", orient="records", lines=True)
s.iloc[[1]].to_json("log.jsonl", orient="records", lines=True, mode="a")
print(open("log.jsonl").read())
'''),
          py('s.to_json("log.json", orient="columns", mode="a")'),
          ),
        S("compression — compressed output", ["compression"],
          py('''
import os
df.to_json("all.jsonl", orient="records", lines=True)
df.to_json("all.jsonl.gz", orient="records", lines=True)
print(os.path.getsize("all.jsonl"), os.path.getsize("all.jsonl.gz"))
'''),
          ),
        S("storage_options — remote storage", ["storage_options"],
          md("Options for `fsspec` when writing to `s3://`, `gs://` and so on. Not run here:"),
          norun('df.to_json("s3://evals/run-42/preds.jsonl", orient="records", lines=True, storage_options={"anon": False})'),
          ),
    ],
    gotchas=[
        "NaN is written as `null`, which reads back as NaN or `None` depending on the column type.",
        "Writing SFT data? Build a column of dicts or lists per row (e.g. `messages`) and write with `orient='records', lines=True`. The nesting is preserved.",
        "`to_json` without a path returns one big string, so don't use it on a 1M-row frame just to print it.",
    ],
)

SPECS = [read_csv, read_json, to_csv, to_json]
