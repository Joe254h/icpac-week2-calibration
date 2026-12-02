#!/usr/bin/env python3
"""One pass over the feature table: keep the columns the ECMWF-only methods need.

    python -m calib.extract_columns --month 1     # x 12, one job per month

The table rows are (case, cell) with 121 columns; /scratch reads new data at about 116 MB/s, so
group 1 should not reread 315 GB. This writes, per month, (cases x cells) float32 arrays of
truth, raw ECMWF and MBC (about 0.9 GB per month on the full mask), and once the cell weights
and coordinates. Every case must have the same cells in the same order; the job stops if not.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from calib import common as C


def extract(month: int) -> None:
    metas, cols = C.manifest()
    m = metas[month - 1]
    width = m["row_width"]
    idx = {k: cols.index(v) for k, v in C.BASE_COLUMNS.items()}
    ranges = m["case_ranges"]
    n = ranges[0]["count"]
    if any(r["count"] != n for r in ranges):
        raise RuntimeError(f"month {month}: cases have different cell counts")
    dest = C.COLUMNS / f"month_{month:02d}"
    dest.mkdir(parents=True, exist_ok=True)
    out = {k: np.lib.format.open_memmap(dest / f"{k}.tmp.npy", mode="w+", dtype=np.float32, shape=(len(ranges), n))
           for k in ("truth", "raw", "mbc")}  # fmt: skip
    mm = np.memmap(
        C.FEATURES / f"month_{month:02d}.f32", dtype="<f4", mode="r"
    ).reshape(-1, width)
    ref = None
    for i, r in enumerate(ranges):
        block = np.asarray(
            mm[r["offset"] : r["offset"] + n]
        )  # one sequential read per case
        latlon = block[:, [idx["lat"], idx["lon"]]]
        if ref is None:
            ref = latlon.copy()
            weights = block[:, idx["coslat"]].copy()
        elif not np.array_equal(latlon, ref):
            raise RuntimeError(
                f"month {month}, case {r['date']} {r['year']}: cell order differs"
            )
        for k, arr in out.items():
            arr[i] = block[:, idx[k]]
        if (i + 1) % 50 == 0:
            print(f"M{month:02d}: {i + 1}/{len(ranges)} cases", flush=True)
    for k, a in out.items():
        a.flush()
        del a
        (dest / f"{k}.tmp.npy").replace(dest / f"{k}.npy")
    (dest / "cases.json").write_text(json.dumps({"month": month, "cells": n,
                                                 "cases": [{"date": r["date"], "year": r["year"]} for r in ranges]}))  # fmt: skip
    # cell weights and coordinates: identical for every month (checked when they already exist)
    for name, arr in (("coslat", weights), ("lat", ref[:, 0]), ("lon", ref[:, 1])):
        p = C.COLUMNS / f"{name}.npy"
        if p.is_file():
            if not np.array_equal(np.load(p), arr):
                raise RuntimeError(
                    f"month {month}: {name} differs from the other months"
                )
        else:
            np.save(C.COLUMNS / f"{name}.{month:02d}.tmp.npy", arr)
            (C.COLUMNS / f"{name}.{month:02d}.tmp.npy").replace(p)
    print(f"PASS M{month:02d}: {len(ranges)} cases x {n} cells -> {dest}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", type=int, required=True)
    a = ap.parse_args()
    extract(a.month)
    return 0


if __name__ == "__main__":
    sys.exit(main())
