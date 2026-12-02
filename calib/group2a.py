#!/usr/bin/env python3
"""Group 2a: statistical post-processing (part 1 of the build).

    python -m calib.group2a mos --month 1 --fold 0     # 2.1 MOS regression per cell, 72 jobs
    python -m calib.group2a mos_report                 # rank 2.1 against MBC on the full mask
    python -m calib.group2a gram --month 1             # one pass over the table, 12 jobs
    python -m calib.group2a gram_check                 # MBC RMSE implied by the statistics

2.1 (ECMWF only, per cell and calendar month, fitted on the training years of each fold):
  mos_raw   y = mean(O) + b (F - mean(F)),   b = cov(F, O) / var(F)
  mos_mbc   the same regression on the MBC forecast instead of raw ECMWF
References on the same cases: climatology, raw, mbc. 2.1 is a stage-1 rival: it beat MBC on the
1-in-4 table, so it is ranked against MBC on the full mask before group 2 builds on MBC.

The statistics pass reads every row of the table once and stores, for each year x month x
country, the weighted sums Z'WZ of Z = [1, all 119 inputs, truth] (cos-latitude weights). Every
linear method of group 2a (multiple regression, ridge, lasso, elastic net, PCR, the G4
"persistence" subset, the 24-input comparison) is then fitted from these sums in seconds, for any
season, region or target (the residual truth - MBC is a linear combination of the columns). The
same pass keeps a fixed row sample (every 64th cell, all columns) for quantile regression, GAM
and later Optuna tuning.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys

import numpy as np

from calib import common as C

SAMPLE_EVERY = 64
MOS_METHODS = ["climatology", "raw", "mbc", "mos_raw", "mos_mbc"]


# ---------------------------------------------------------------- 2.1 MOS per cell
def regress(xt, ot, x):
    mx, mo = xt.mean(0), ot.mean(0)
    b = ((xt - mx) * (ot - mo)).mean(0) / np.maximum(((xt - mx) ** 2).mean(0), 1e-6)
    return mo + b * (x - mx)


def run_mos(month: int, fold: int) -> None:
    arr, w, cases = C.load_month_columns(month)
    years = np.array([y for _, y in cases])
    test = np.isin(years, C.FOLDS[fold])
    tr = ~test
    O = np.asarray(arr["truth"], np.float64)
    F = np.asarray(arr["raw"], np.float64)
    M = np.asarray(arr["mbc"], np.float64)
    if test.any():
        p = {"climatology": np.broadcast_to(O[tr].mean(0), F[test].shape), "raw": F[test], "mbc": M[test],
             "mos_raw": regress(F[tr], O[tr], F[test]), "mos_mbc": regress(M[tr], O[tr], M[test])}  # fmt: skip
    else:
        p = {m: np.zeros((0, O.shape[1])) for m in MOS_METHODS}
    o, w64 = O[test], w.astype(np.float64)
    out = {}
    for m in MOS_METHODS:
        f = np.maximum(p[m], 0)
        out[f"sums_{m}"] = C.case_sums(f, o, w64)
        e = f - o
        out[f"sse_{m}"] = (e * e).sum(0).astype(np.float32)
        out[f"se_{m}"] = e.sum(0).astype(np.float32)
    dest = C.out_dir("group2a") / "mos"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / f"m{month:02d}_f{fold}.npz", case_date=np.array([cases[i][0] for i in np.flatnonzero(test)]),
                        case_year=years[test], n_cases=np.int32(test.sum()), **out)  # fmt: skip
    print(f"PASS mos M{month:02d} fold {fold}: {int(test.sum())} cases", flush=True)


def mos_report() -> None:
    root = C.out_dir("group2a")
    files = sorted(glob.glob(str(root / "mos" / "m*_f*.npz")))
    if len(files) != 12 * len(C.FOLDS):
        raise RuntimeError(f"{len(files)} MOS results, expected {12 * len(C.FOLDS)}")
    sums, keys = {m: [] for m in MOS_METHODS}, []
    ncell = np.load(C.COLUMNS / "coslat.npy").size
    sse = {m: np.zeros(ncell) for m in MOS_METHODS}
    n = 0
    for p in files:
        with np.load(p) as z:
            keys += list(zip(z["case_date"], z["case_year"].tolist()))
            n += int(z["n_cases"])
            for m in MOS_METHODS:
                sums[m].append(z[f"sums_{m}"])
                sse[m] += z[f"sse_{m}"]
    sums = {m: np.vstack(v) for m, v in sums.items()}
    years = np.array([y for _, y in keys])
    season = np.array([C.SEASON[C.hindcast_month(d)] for d, _ in keys])
    print(
        f"2.1 MOS regression per cell vs MBC, {C.TAG} table, out of fold (six year-block folds)"
    )
    for label, base in (
        ("2005-2021", np.ones(len(keys), bool)),
        ("2006-2021", years > min(C.YEARS)),
    ):
        print(
            f"\n{label}: {'method':12s} {'RMSE':>7s} {'MAE':>7s} {'bias':>7s} {'r':>6s}  RMSE DJF / MAM / JJA / SON"
        )
        for m in sorted(
            MOS_METHODS, key=lambda m: C.stats(sums[m][base].sum(0))["rmse"]
        ):
            st = C.stats(sums[m][base].sum(0))
            seas = " / ".join(
                f"{C.stats(sums[m][base & (season == s)].sum(0))['rmse']:.2f}"
                for s in ("DJF", "MAM", "JJA", "SON")
            )
            print(
                f"{'':11s}{m:12s} {st['rmse']:7.3f} {st['mae']:7.3f} {st['bias']:+7.3f} {st['r']:6.3f}  {seas}"
            )
    yrs = sorted(set(years))
    wins = sum(
        C.stats(sums["mos_raw"][years == y].sum(0))["rmse"]
        < C.stats(sums["mbc"][years == y].sum(0))["rmse"]
        for y in yrs
    )
    print(f"\nmos_raw beats MBC in {wins} of {len(yrs)} years")
    np.savez_compressed(
        root / "MOS_CELL_RMSE.npz",
        **{m: np.sqrt(sse[m] / max(n, 1)).astype(np.float32) for m in MOS_METHODS},
    )
    print(f"PASS mos report: {root}")


# ---------------------------------------------------------------- statistics pass
def run_gram(month: int) -> None:
    metas, cols = C.manifest()
    m = metas[month - 1]
    width = m["row_width"]
    inputs = cols[2:]  # every input column (the 24 operational + 95 drivers)
    zcols = ["one"] + inputs + ["truth"]
    lat = np.load(C.COLUMNS / "lat.npy")
    lon = np.load(C.COLUMNS / "lon.npy")
    w = np.load(C.COLUMNS / "coslat.npy").astype(np.float64)
    country, names = C.cell_country(lat, lon)
    regions = np.unique(country)
    ncell = lat.size
    sample = np.arange(ncell) % SAMPLE_EVERY == 0
    years = sorted({r["year"] for r in m["case_ranges"]})
    G = np.zeros((len(years), len(regions), len(zcols), len(zcols)))
    order = [cols.index(c) for c in inputs] + [cols.index("truth")]
    mm = np.memmap(
        C.FEATURES / f"month_{month:02d}.f32", dtype="<f4", mode="r"
    ).reshape(-1, width)
    samp_rows, samp_case = [], []
    for i, r in enumerate(m["case_ranges"]):
        block = np.asarray(mm[r["offset"] : r["offset"] + r["count"]])
        if block.shape[0] != ncell:
            raise RuntimeError(
                f"month {month}: case {r['date']} {r['year']} has {block.shape[0]} cells, expected {ncell}"
            )
        Z = np.empty((ncell, len(zcols)))
        Z[:, 0] = 1.0
        Z[:, 1:] = block[:, order]
        Zw = Z * w[:, None]
        yi = years.index(r["year"])
        for k, reg in enumerate(regions):
            sel = country == reg
            G[yi, k] += Z[sel].T @ Zw[sel]
        samp_rows.append(block[sample])
        samp_case.append(np.full(int(sample.sum()), i, np.int32))
        if (i + 1) % 50 == 0:
            print(
                f"gram M{month:02d}: {i + 1}/{len(m['case_ranges'])} cases", flush=True
            )
    dest = C.out_dir("group2a") / "gram"
    dest.mkdir(exist_ok=True)
    np.savez(dest / f"gram_m{month:02d}.npz", G=G, years=np.array(years), regions=regions, zcols=np.array(zcols),
             region_names=np.array(names))  # fmt: skip
    np.savez(dest / f"sample_m{month:02d}.npz", rows=np.concatenate(samp_rows), case=np.concatenate(samp_case),
             columns=np.array(cols), cell=np.flatnonzero(sample), country=country[sample],
             case_date=np.array([r["date"] for r in m["case_ranges"]]), case_year=np.array([r["year"] for r in m["case_ranges"]]))  # fmt: skip
    print(
        f"PASS gram M{month:02d}: {len(m['case_ranges'])} cases, {len(regions)} regions, {len(zcols)} columns",
        flush=True,
    )


def gram_check() -> None:
    """The weighted MBC RMSE from the sums must equal group 1's direct value (2005-2021)."""
    tot, w = 0.0, 0.0
    for month in range(1, 13):
        with np.load(C.out_dir("group2a") / "gram" / f"gram_m{month:02d}.npz") as z:
            zc = list(z["zcols"])
            G = z["G"].sum((0, 1))
        t, b = zc.index("truth"), zc.index("MBC_forecast_mmweek")
        tot += G[t, t] - 2 * G[t, b] + G[b, b]
        w += G[0, 0]
    print(f"MBC RMSE from the statistics, 2005-2021: {np.sqrt(tot / w):.3f} mm/week "
          f"(compare GROUP1_METRICS.csv, group 'all', method mbc)")  # fmt: skip
    print(json.dumps({"weight_sum": w, "rmse_mbc": float(np.sqrt(tot / w))}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mos", "mos_report", "gram", "gram_check"])
    ap.add_argument("--month", type=int)
    ap.add_argument("--fold", type=int)
    a = ap.parse_args()
    if a.mode == "mos":
        run_mos(a.month, a.fold)
    elif a.mode == "mos_report":
        mos_report()
    elif a.mode == "gram":
        run_gram(a.month)
    else:
        gram_check()
    return 0


if __name__ == "__main__":
    sys.exit(main())
