# `DataFrame.to_markdown`

> **Tier:** Almost weekly · **pandas 3.1.1** · [official docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_markdown.html) · [all functions](README.md) · [dataset](00_dataset.md)

**What it does:** Renders the DataFrame as a Markdown (or other text) table. It needs the `tabulate` package.

**Where you'll use it in the ladder:** Every stage exits with a README number, plus the benchmark tables in the evidence packs ("≥ 3 trade-offs"). Generating them from the DataFrame keeps the README in sync with the data.

**Returns:** The table as a `str` (or `None` when writing to `buf`).

```python
DataFrame.to_markdown(buf=None, *, mode='wt', index=True, storage_options=None, **kwargs)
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
lab = df.dropna(subset=["gold"]).assign(correct=lambda d: d.gold == d.pred)
report = lab.groupby("model").agg(n=("correct", "size"), accuracy=("correct", "mean"), p50_ms=("latency_ms", "median")).round(3)
print(report.to_markdown())
```

```
| model   |   n |   accuracy |   p50_ms |
|:--------|----:|-----------:|---------:|
| llm     |  16 |      0.875 |      710 |
| tfidf   |  14 |      0.714 |       10 |
```

## 2. index — hide the index

```python
print(report.reset_index().to_markdown(index=False))
```

```
| model   |   n |   accuracy |   p50_ms |
|:--------|----:|-----------:|---------:|
| llm     |  16 |      0.875 |      710 |
| tfidf   |  14 |      0.714 |       10 |
```

## 3. **kwargs — tabulate options

`floatfmt` formats numbers (`'.1%'` gives percentages), and `colalign` aligns columns:

```python
print(report.reset_index().to_markdown(index=False, floatfmt=(".0f", ".0f", ".1%", ".0f"), colalign=("left", "right", "right", "right")))
```

```
| model   |   n |   accuracy |   p50_ms |
|:--------|----:|-----------:|---------:|
| llm     |  16 |      87.5% |      710 |
| tfidf   |  14 |      71.4% |       10 |
```

`tablefmt` switches the format. The default is `'pipe'` (GitHub-compatible Markdown, shown above); others include `'github'`, `'grid'`, `'simple'`, `'latex'` and `'html'`:

```python
print(report.to_markdown(tablefmt="grid"))
```

```
+---------+-----+------------+----------+
| model   |   n |   accuracy |   p50_ms |
+=========+=====+============+==========+
| llm     |  16 |      0.875 |      710 |
+---------+-----+------------+----------+
| tfidf   |  14 |      0.714 |       10 |
+---------+-----+------------+----------+
```

```python
print(report.to_markdown(tablefmt="latex"))
```

```
\begin{tabular}{lrrr}
\hline
 model   &   n &   accuracy &   p50\_ms \\
\hline
 llm     &  16 &      0.875 &      710 \\
 tfidf   &  14 &      0.714 &       10 \\
\hline
\end{tabular}
```

`headers` replaces the column names:

```python
print(report.to_markdown(headers=["model", "N", "Acc", "p50 (ms)"]))
```

```
| model   |   N |   Acc |   p50 (ms) |
|:--------|----:|------:|-----------:|
| llm     |  16 | 0.875 |        710 |
| tfidf   |  14 | 0.714 |         10 |
```

## 4. buf / mode — write into a README

```python
with open("README_results.md", "w") as f:
    f.write("## Results\n\n")
report.to_markdown("README_results.md", mode="at")
print(open("README_results.md").read())
```

```
## Results

| model   |   n |   accuracy |   p50_ms |
|:--------|----:|-----------:|---------:|
| llm     |  16 |      0.875 |      710 |
| tfidf   |  14 |      0.714 |       10 |
```

## 5. storage_options — remote files

Options for `fsspec` when `buf` is a remote URL. Not run here:

```python
report.to_markdown("s3://reports/run-42.md", storage_options={"anon": False})
```

## Gotchas

- `ImportError: Missing optional dependency 'tabulate'` means you need `pip install tabulate`.
- Round before rendering (`.round(3)`), or pass `floatfmt`. Unrounded floats make unreadable READMEs.

## Quick reference

| Parameter | Default | Meaning |
|---|---|---|
| `buf` | `None` | file path or buffer to write to; `None` returns the string |
| `mode` | `'wt'` | file mode when `buf` is a path (`'wt'` overwrite, `'at'` append) |
| `index` | `True` | include the index column |
| `storage_options` | `None` | options for remote storage |
| `**kwargs` | — | passed to `tabulate`: `tablefmt`, `floatfmt`, `headers`, `colalign`, … |
