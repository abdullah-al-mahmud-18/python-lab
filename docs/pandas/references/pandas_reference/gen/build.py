"""Build all reference files:  python build.py [slug ...]"""
import importlib
import sys
from pathlib import Path

from engine import render, CoverageError

OUT = Path(__file__).parent.parent      # writes the .md files next to this gen/ folder
OUT.mkdir(exist_ok=True)

MODULES = ["specs_daily_a", "specs_daily_b", "specs_daily_c",
           "specs_weekly_a", "specs_weekly_b", "specs_weekly_c",
           "specs_less_a", "specs_less_b"]


def all_specs():
    specs = []
    for m in MODULES:
        try:
            mod = importlib.import_module(m)
        except ModuleNotFoundError as e:
            if e.name == m:
                continue
            raise
        specs.extend(mod.SPECS)
    return specs


if __name__ == "__main__":
    only = set(sys.argv[1:])
    failed = []
    for spec in all_specs():
        if only and spec["slug"] not in only:
            continue
        try:
            p = render(spec, OUT)
            print("ok ", p.name)
        except CoverageError as e:
            failed.append(str(e))
            print("COVERAGE", e)
    from extras import dataset_md, readme_md
    dataset_md(OUT)
    readme_md(OUT, all_specs())
    if failed:
        sys.exit(1)
