#!/usr/bin/env python3
"""Aggregate per-dataset UniTVelo runs into tables/summary_UniTVelo.csv."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import common_eval as C  # noqa: E402

OUT = HERE.parent


def main():
    C.tee(OUT / "logs" / "aggregate_unitvelo.log")
    tables, rows = [], []
    for ds in C.DATASETS:
        t = OUT / "tables" / f"edges_{ds}_UniTVelo.csv"
        j = OUT / "results" / f"{ds}_UniTVelo.json"
        if not t.exists() or not j.exists():
            raise SystemExit(f"missing UniTVelo output for {ds}: "
                             f"{t.exists()=} {j.exists()=}")
        tables.append(pd.read_csv(t))
        rows.append(json.loads(j.read_text()))
    C.summarize("UniTVelo", tables, rows, outdir=OUT)


if __name__ == "__main__":
    main()
