"""Render one markdown reference file per pandas function from a spec.

Every ("py", code) block is executed in a fresh namespace (shared within one file),
inside a scratch folder that holds tickets.csv / teams.csv. The printed output,
warnings and exceptions are captured and written under the code block.
"""
from __future__ import annotations

import ast
import contextlib
import inspect
import io
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent

SETUP = '''import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 45)

df = pd.read_csv("tickets.csv")      # 32 rows — see 00_dataset.md
teams = pd.read_csv("teams.csv")     # 4-row lookup table (label → team, SLA)'''

TIER_NAMES = {"daily": "Almost daily", "weekly": "Almost weekly", "less": "Less frequently"}


class CoverageError(Exception):
    pass


# ---------------------------------------------------------------- execution
def run_block(code: str, ns: dict) -> str:
    buf = io.StringIO()
    tree = ast.parse(code)
    last_expr = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = ast.Expression(tree.body.pop().value)
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(buf):
        warnings.simplefilter("always")
        try:
            exec(compile(tree, "<ex>", "exec"), ns)
            if last_expr is not None:
                val = eval(compile(last_expr, "<ex>", "eval"), ns)
                if val is not None:
                    print(val)
        except Exception as e:  # noqa: BLE001 — errors are part of the docs
            msg = str(e).strip().splitlines()[0] if str(e).strip() else ""
            print(f"{type(e).__name__}: {msg}")
    out = buf.getvalue().rstrip("\n")
    seen = set()
    wlines = []
    for w in caught:
        line = f"{w.category.__name__}: {str(w.message).strip().splitlines()[0]}"
        if line not in seen and "numexpr" not in line.lower() and w.category is not ResourceWarning:
            seen.add(line)
            wlines.append(line)
    if wlines:
        out = (out + "\n" if out else "") + "\n".join(wlines)
    return out


# ---------------------------------------------------------------- signature
def _fmt_default(d) -> str:
    if d is inspect.Parameter.empty:
        return ""
    r = repr(d)
    if "NoDefault" in r or "no_default" in r:
        return "<no_default>"
    if r.startswith("<class "):
        return r.split("'")[1]
    return r


def sig_params(obj) -> list[inspect.Parameter]:
    ps = list(inspect.signature(obj).parameters.values())
    return [p for p in ps if p.name != "self"]


def format_signature(title: str, obj) -> str:
    parts, star_done = [], False
    for p in sig_params(obj):
        if p.kind is p.KEYWORD_ONLY and not star_done:
            parts.append("*")
            star_done = True
        if p.kind is p.VAR_POSITIONAL:
            parts.append(f"*{p.name}")
            star_done = True
            continue
        if p.kind is p.VAR_KEYWORD:
            parts.append(f"**{p.name}")
            continue
        d = _fmt_default(p.default)
        parts.append(f"{p.name}={d}" if d else p.name)
    one = f"{title}({', '.join(parts)})"
    if len(one) <= 90:
        return one
    return f"{title}(\n    " + ",\n    ".join(parts) + ",\n)"


def param_key(p: inspect.Parameter) -> str:
    if p.kind is p.VAR_POSITIONAL:
        return f"*{p.name}"
    if p.kind is p.VAR_KEYWORD:
        return f"**{p.name}"
    return p.name


# ---------------------------------------------------------------- render
def check_coverage(spec: dict) -> None:
    if spec.get("obj") is None:
        return
    sig = [param_key(p) for p in sig_params(spec["obj"])]
    ref = list(spec["params"].keys())
    missing = [p for p in sig if p not in ref]
    extra = [p for p in ref if p not in sig]
    in_sections = {p for s in spec["sections"] for p in s.get("params", [])}
    unexplained = [p for p in sig if p not in in_sections]
    if missing or extra or unexplained:
        raise CoverageError(f"{spec['slug']}: missing={missing} extra={extra} no-section={unexplained}")


def render(spec: dict, outdir: Path) -> Path:
    check_coverage(spec)
    lines: list[str] = []
    add = lines.append
    tier = TIER_NAMES[spec["tier"]]
    add(f"# `{spec['title']}`\n")
    add(f"> **Tier:** {tier} · **pandas 3.1.1** · [official docs]({spec['url']}) · "
        f"[all functions](README.md) · [dataset](00_dataset.md)\n")
    add(f"**What it does:** {spec['what']}\n")
    add(f"**Where you'll use it in the ladder:** {spec['ladder']}\n")
    add(f"**Returns:** {spec['returns']}\n")
    if spec.get("obj") is not None:
        add("```python\n" + format_signature(spec["title"], spec["obj"]) + "\n```\n")
    elif spec.get("sig_text"):
        add("```python\n" + spec["sig_text"] + "\n```\n")
    if spec.get("intro"):
        add(spec["intro"].strip() + "\n")

    add("## Setup (same in every file)\n")
    add("```python\n" + SETUP + "\n```\n")
    add("Outputs below come from running each block **in order** on pandas 3.1.1. "
        "Long results are trimmed with `.head()` or a column selection *in the code itself*, "
        "so what you see is exactly what that code prints.\n")

    tmp = Path(tempfile.mkdtemp())
    for f in ("tickets.csv", "teams.csv"):
        shutil.copy(HERE / f, tmp / f)
    cwd = os.getcwd()
    os.chdir(tmp)
    ns: dict = {}
    try:
        run_block(SETUP, ns)
        for n, sec in enumerate(spec["sections"], 1):
            add(f"## {n}. {sec['h']}\n")
            for kind, content in sec["body"]:
                if kind == "md":
                    add(inspect.cleandoc(content) + "\n")
                elif kind in ("py", "py-norun"):
                    code = inspect.cleandoc(content)
                    add("```python\n" + code + "\n```\n")
                    if kind == "py":
                        out = run_block(code, ns)
                        if out:
                            add("```\n" + out + "\n```\n")
                else:
                    raise ValueError(kind)
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)

    if spec.get("gotchas"):
        add("## Gotchas\n")
        for g in spec["gotchas"]:
            add(f"- {inspect.cleandoc(g)}")
        add("")

    if spec.get("obj") is not None:
        add("## Quick reference\n")
        add("| Parameter | Default | Meaning |")
        add("|---|---|---|")
        defaults = {param_key(p): _fmt_default(p.default) for p in sig_params(spec["obj"])}
        for name, desc in spec["params"].items():
            d = defaults.get(name, "")
            d = f"`{d}`" if d else "required" if not name.startswith("*") else "—"
            add(f"| `{name}` | {d} | {desc} |")
        add("")
    elif spec.get("params"):
        add("## Quick reference\n")
        add("| Input | Meaning |")
        add("|---|---|")
        for name, desc in spec["params"].items():
            add(f"| `{name}` | {desc} |")
        add("")

    path = outdir / f"{spec['file']}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
