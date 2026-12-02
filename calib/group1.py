#!/usr/bin/env python3
"""Group 1: bias correction of the ECMWF week-2 forecast (ECMWF only, per 0.05 degree cell).

    python -m calib.group1 cell --month 1 --fold 0      # 12 months x 6 folds = 72 jobs
    python -m calib.group1 online --chunk 0 --chunks 16  # 16 jobs, split by cell
    python -m calib.group1 report

Per cell and calendar month, fitted on the training years of each fold (F forecast, O observed,
bars = training means; wet = at least 1 mm/week):
  climatology, raw                  references
  1.1 additive                      F + (O_bar - F_bar)
  1.2 linear_scaling                F * clip(O_bar / F_bar, 0.2, 3)
  1.3 mbc                           the operational column (factors that leave out the case's year)
  1.4 loci                          threshold F so its wet share matches O, then scale wet intensity
  1.5 variance_scaling              on square roots, spread ratio capped at 3
  1.6 power                         a * F^b, b in [0.3, 3] matches the coefficient of variation, a the mean;
                                    capped at twice the wettest training week
  1.7 qm_empirical                  F_O^-1(F_F(F)) with the training years
  1.8 qm_gamma                      dry share + gamma fitted to wet weeks, for F and O
  1.9 qdm                           F * Q_O(tau) / Q_F(tau): keeps the forecast's relative signal
  1.10 wetday                       F set to 0 below the threshold that matches the observed wet share
Past years only (the five years before each scored year; 2005 is not scored):
  1.13 rolling_window               linear scaling on the previous five years
Online, in date order, using errors known 16 days after each start (2005 is spin-up):
  1.11 abc_add_w, abc_mult_w        decaying-average bias / ratio on raw ECMWF, w = 0.02, 0.05, 0.10
       mbc_abc_w                    decaying-average bias on top of the operational MBC column. Caveat: that
                                    column's factors leave out only the case's own year (later years are
                                    used), so mbc_abc is NOT reproducible live; the other online methods are
  1.12 kalman                       bias with a Kalman gain from the running error variance
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from datetime import date as Date
from datetime import timedelta

import numpy as np

from calib import common as C

WET = 1.0  # mm/week
CELL_METHODS = ["climatology", "raw", "additive", "linear_scaling", "mbc", "loci", "variance_scaling", "power",
                "qm_empirical", "qm_gamma", "qdm", "wetday", "rolling_window"]  # fmt: skip
WEIGHTS = (0.02, 0.05, 0.10)
ONLINE_METHODS = [
    f"{k}_{w}" for k in ("abc_add", "abc_mult", "mbc_abc") for w in WEIGHTS
] + ["kalman"]
LAG_DAYS = 16
ROLL_YEARS = 5


# ---------------------------------------------------------------- per-cell methods
def masked_mean(a, m):
    n = m.sum(0)
    return np.where(n > 0, np.where(m, a, 0).sum(0) / np.maximum(n, 1), np.nan), n


def quantile_map(fs_sorted, os_sorted, x):
    """Row-wise empirical quantile mapping; also returns Q_F(tau) for QDM."""
    n = fs_sorted.shape[0]
    cols = np.arange(x.shape[1])
    out, qf = np.empty_like(x), np.empty_like(x)
    for k in range(x.shape[0]):
        rank = (fs_sorted < x[k]).sum(0) + 0.5 * (fs_sorted == x[k]).sum(0)
        q = np.clip(rank / n, 0, 1) * (n - 1)
        lo = np.floor(q).astype(int)
        hi = np.minimum(lo + 1, n - 1)
        fr = q - lo
        out[k] = os_sorted[lo, cols] * (1 - fr) + os_sorted[hi, cols] * fr
        qf[k] = fs_sorted[lo, cols] * (1 - fr) + fs_sorted[hi, cols] * fr
    return out, qf


def gamma_params(v):
    """Dry share and method-of-moments gamma (shape, scale) of the wet values, per cell."""
    wet = v >= WET
    p0 = 1 - wet.mean(0)
    ex = v - WET  # the gamma describes the wet excess above the 1 mm threshold
    m, n = masked_mean(ex, wet)
    var = np.where(
        n > 1,
        np.where(wet, (ex - np.nan_to_num(m)) ** 2, 0).sum(0) / np.maximum(n - 1, 1),
        np.nan,
    )
    shape = np.where((var > 1e-6) & (m > 0), m * m / np.maximum(var, 1e-6), np.nan)
    scale = np.where(shape > 0, np.nan_to_num(m) / np.maximum(shape, 1e-6), np.nan)
    return p0, shape, scale


def power_fit(Ft, Ot):
    """b so that CV(F^b) = CV(O) (bisection over cells at once), then a = mean(O) / mean(F^b)."""
    F = np.maximum(Ft, 0)
    target = Ot.std(0) / np.maximum(Ot.mean(0), 1e-6)
    lo, hi = (
        np.full(F.shape[1], 0.3),
        np.full(F.shape[1], 3.0),
    )  # bounded: large b explodes
    for _ in range(35):
        b = (lo + hi) / 2
        Fb = F**b
        cv = Fb.std(0) / np.maximum(Fb.mean(0), 1e-9)
        up = cv < target  # CV grows with b
        lo, hi = np.where(up, b, lo), np.where(up, hi, b)
    b = (lo + hi) / 2
    a = Ot.mean(0) / np.maximum((F**b).mean(0), 1e-9)
    ok = (F.std(0) > 1e-6) & np.isfinite(a)
    return np.where(ok, a, 1.0), np.where(ok, b, 1.0)


def cell_forecasts(O, F, M, years, train, test, roll_ok):
    from scipy import stats as st

    Ot, Ft = O[train], F[train]
    x = F[test]
    mo, mf = Ot.mean(0), Ft.mean(0)
    p = {"climatology": np.broadcast_to(mo, x.shape), "raw": x, "additive": x + (mo - mf),
         "linear_scaling": x * np.clip(mo / np.maximum(mf, 1e-6), 0.2, 3.0), "mbc": M[test]}  # fmt: skip
    # wet-share threshold of the forecast and LOCI intensity scaling
    wet_share = (Ot >= WET).mean(0)
    fs = np.sort(Ft, axis=0)
    k = np.clip(
        np.round((1 - wet_share) * (fs.shape[0] - 1)).astype(int), 0, fs.shape[0] - 1
    )
    thr = fs[k, np.arange(fs.shape[1])]
    mo_wet, _ = masked_mean(Ot, Ot >= WET)
    mf_wet, _ = masked_mean(Ft, Ft > thr)
    s = np.where(np.isfinite(mo_wet) & np.isfinite(mf_wet), (np.nan_to_num(mo_wet) - WET) /
                 np.maximum(np.nan_to_num(mf_wet) - thr, 1e-3), 1.0)  # fmt: skip
    s = np.clip(s, 0.0, 5.0)
    p["loci"] = np.where(x > thr, WET + s * (x - thr), 0.0)
    p["wetday"] = np.where(x > thr, x, 0.0)
    # variance scaling on square roots
    so, sf = np.sqrt(np.maximum(Ot, 0)), np.sqrt(np.maximum(Ft, 0))
    ratio = np.clip(so.std(0) / np.maximum(sf.std(0), 1e-6), 0.0, 3.0)
    p["variance_scaling"] = (
        so.mean(0) + ratio * (np.sqrt(np.maximum(x, 0)) - sf.mean(0))
    ) ** 2
    a, b = power_fit(Ft, Ot)
    # never beyond twice the wettest training week of the cell
    p["power"] = np.minimum(a * np.maximum(x, 0) ** b, 2.0 * Ot.max(0))
    # quantile mapping and QDM
    os_ = np.sort(Ot, axis=0)
    qm, qf = quantile_map(fs, os_, x)
    p["qm_empirical"] = qm
    p["qdm"] = np.where(x >= 0.1, x * np.clip(qm / np.maximum(qf, 0.1), 0.0, 5.0), 0.0)
    # parametric (gamma) quantile mapping
    p0f, kf, tf = gamma_params(Ft)
    p0o, ko, to = gamma_params(Ot)
    with np.errstate(all="ignore"):
        u = p0f + (1 - p0f) * st.gamma.cdf(x - WET, kf, scale=tf)
        u = np.where(x < WET, 0.0, np.clip(u, 0, 0.999))
        v = np.clip((u - p0o) / np.maximum(1 - p0o, 1e-6), 0, 0.999)
        g = WET + st.gamma.ppf(v, ko, scale=to)
    good = np.isfinite(g) & np.isfinite(kf) & np.isfinite(ko)
    p["qm_gamma"] = np.where(u <= p0o, 0.0, np.where(good, g, qm))
    # rolling window: linear scaling on the five years before each scored year (past only)
    rw = np.zeros_like(x)
    ty = years[test]
    for y in np.unique(ty):
        past = (years >= y - ROLL_YEARS) & (years < y)
        sel = ty == y
        if past.any():
            fac = np.clip(O[past].mean(0) / np.maximum(F[past].mean(0), 1e-6), 0.2, 3.0)
            rw[sel] = x[sel] * fac
    p["rolling_window"] = rw
    return p, roll_ok


def run_cell(month: int, fold: int) -> None:
    arr, w, cases = C.load_month_columns(month)
    years = np.array([y for _, y in cases])
    test = np.isin(years, C.FOLDS[fold])
    train = ~test
    O = np.asarray(arr["truth"], np.float64)
    F = np.asarray(arr["raw"], np.float64)
    M = np.asarray(arr["mbc"], np.float64)
    roll_ok = years[test] > min(C.YEARS)  # 2005 has no past years
    if (
        not test.any()
    ):  # still write a (empty) result so the report sees every month-fold
        preds = {m: np.zeros((0, O.shape[1])) for m in CELL_METHODS}
    else:
        preds, _ = cell_forecasts(O, F, M, years, train, test, roll_ok)
    o, w64 = O[test], w.astype(np.float64)
    sums, cell_sse, cell_se, scored = {}, {}, {}, {}
    for m in CELL_METHODS:
        f = np.maximum(np.nan_to_num(preds[m], nan=0.0), 0)
        s = C.case_sums(f, o, w64)
        if m == "rolling_window":
            s[~roll_ok] = 0.0  # not scored without past years
            f = np.where(roll_ok[:, None], f, o)  # unscored cases add no error ...
        scored[m] = (
            int(roll_ok.sum()) if m == "rolling_window" else int(test.sum())
        )  # ... nor count
        sums[m] = s
        e = f - o
        cell_sse[m] = (e * e).sum(0).astype(np.float32)
        cell_se[m] = e.sum(0).astype(np.float32)
    dest = C.out_dir("group1") / "cell"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / f"m{month:02d}_f{fold}.npz", methods=np.array(CELL_METHODS),
                        case_date=np.array([cases[i][0] for i in np.flatnonzero(test)]), case_year=years[test],
                        n_cases=np.int32(test.sum()), **{f"sums_{m}": sums[m] for m in CELL_METHODS},
                        **{f"sse_{m}": cell_sse[m] for m in CELL_METHODS},
                        **{f"se_{m}": cell_se[m] for m in CELL_METHODS},
                        **{f"ncase_{m}": np.int32(scored[m]) for m in CELL_METHODS})  # fmt: skip
    rm = {
        m: np.sqrt(sums[m][:, 1].sum() / max(sums[m][:, 0].sum(), 1e-9))
        for m in CELL_METHODS
    }
    print(
        f"PASS M{month:02d} fold {fold}: "
        + ", ".join(f"{m} {v:.3f}" for m, v in rm.items()),
        flush=True,
    )


# ---------------------------------------------------------------- online methods
def run_online(chunk: int, chunks: int) -> None:
    w_all = np.load(C.COLUMNS / "coslat.npy")
    ncell = w_all.size
    edges = np.linspace(0, ncell, chunks + 1).astype(int)
    a, b = edges[chunk], edges[chunk + 1]
    w = w_all[a:b].astype(np.float64)
    items = []
    for month in range(1, 13):
        arr, _, cases = C.load_month_columns(month)
        O, F, M = (
            np.asarray(arr[k][:, a:b], np.float32) for k in ("truth", "raw", "mbc")
        )
        for i, (d, y) in enumerate(cases):
            items.append((Date(y, int(d[5:7]), int(d[8:10])), d, y, O[i], F[i], M[i]))
    items.sort(key=lambda t: t[0])
    n = b - a
    st = {
        wt: {"b": np.zeros(n), "mo": None, "mf": None, "bm": np.zeros(n)}
        for wt in WEIGHTS
    }
    kal = {"b": np.zeros(n), "P": np.full(n, 25.0), "R": np.full(n, 100.0)}
    pending, rows, meta = [], {m: [] for m in ONLINE_METHODS}, []
    sse = {m: np.zeros(n) for m in ONLINE_METHODS}
    se = {m: np.zeros(n) for m in ONLINE_METHODS}
    for day, d, y, o, x, mbc in items:
        ready = sorted((p for p in pending if p[0] <= day), key=lambda p: p[0])
        pending = [p for p in pending if p[0] > day]
        for _, po, px, pm in ready:
            po, px, pm = (
                po.astype(np.float64),
                px.astype(np.float64),
                pm.astype(np.float64),
            )
            for wt, s in st.items():
                s["b"] = (1 - wt) * s["b"] + wt * (px - po)
                s["bm"] = (1 - wt) * s["bm"] + wt * (pm - po)
                s["mo"] = po if s["mo"] is None else (1 - wt) * s["mo"] + wt * po
                s["mf"] = px if s["mf"] is None else (1 - wt) * s["mf"] + wt * px
            e = px - po
            kal["R"] = 0.95 * kal["R"] + 0.05 * (e - kal["b"]) ** 2
            kal["P"] = kal["P"] + 0.01 * kal["R"]
            gain = kal["P"] / (kal["P"] + kal["R"])
            kal["b"] = kal["b"] + gain * (e - kal["b"])
            kal["P"] = (1 - gain) * kal["P"]
        if y > min(C.YEARS):  # 2005 is spin-up
            x64, o64 = x.astype(np.float64), o.astype(np.float64)
            fc = {}
            for wt, s in st.items():
                fc[f"abc_add_{wt}"] = x64 - s["b"]
                ratio = (
                    np.ones(n)
                    if s["mo"] is None
                    else np.clip(s["mo"] / np.maximum(s["mf"], 1e-6), 0.2, 3.0)
                )
                fc[f"abc_mult_{wt}"] = x64 * ratio
                fc[f"mbc_abc_{wt}"] = mbc.astype(np.float64) - s["bm"]
            fc["kalman"] = x64 - kal["b"]
            for m in ONLINE_METHODS:
                f = np.maximum(fc[m], 0)
                rows[m].append(C.case_sums(f[None], o64[None], w)[0])
                e = f - o64
                sse[m] += e * e
                se[m] += e
            meta.append((d, y))
        pending.append((day + timedelta(days=LAG_DAYS), o, x, mbc))
    dest = C.out_dir("group1") / "online"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / f"chunk{chunk:02d}_of{chunks:02d}.npz", methods=np.array(ONLINE_METHODS),
                        cell_start=np.int64(a), cell_stop=np.int64(b), case_date=np.array([m[0] for m in meta]),
                        case_year=np.array([m[1] for m in meta]), **{f"sums_{m}": np.array(rows[m]) for m in ONLINE_METHODS},
                        **{f"sse_{m}": sse[m].astype(np.float32) for m in ONLINE_METHODS},
                        **{f"se_{m}": se[m].astype(np.float32) for m in ONLINE_METHODS})  # fmt: skip
    print(
        f"PASS online chunk {chunk}/{chunks}: cells {a}-{b}, {len(meta)} scored cases",
        flush=True,
    )


# ---------------------------------------------------------------- report
def report() -> None:
    root = C.out_dir("group1")
    cell_files = sorted(glob.glob(str(root / "cell" / "m*_f*.npz")))
    online_files = sorted(glob.glob(str(root / "online" / "chunk*.npz")))
    if len(cell_files) != 12 * len(C.FOLDS):
        raise RuntimeError(
            f"{len(cell_files)} cell results, expected {12 * len(C.FOLDS)}"
        )
    case_key, sums = [], {}
    ncell = np.load(C.COLUMNS / "coslat.npy").size
    cell_sse = {m: np.zeros(ncell) for m in CELL_METHODS + ONLINE_METHODS}
    cell_se = {m: np.zeros(ncell) for m in CELL_METHODS + ONLINE_METHODS}
    cell_n = {m: np.zeros(ncell) for m in CELL_METHODS + ONLINE_METHODS}
    for p in cell_files:
        with np.load(p) as z:
            keys = list(zip(z["case_date"], z["case_year"].tolist()))
            case_key += keys
            for m in CELL_METHODS:
                sums.setdefault(m, []).append(z[f"sums_{m}"])
                cell_sse[m] += z[f"sse_{m}"]
                cell_se[m] += z[f"se_{m}"]
                cell_n[m] += int(
                    z[f"ncase_{m}"]
                )  # scored cases only (rolling window: not 2005)
    sums = {m: np.vstack(v) for m, v in sums.items()}
    index = {k: i for i, k in enumerate(case_key)}
    if not online_files:
        raise RuntimeError(
            "no online results (adaptive, Kalman): run the online jobs before the report"
        )
    if online_files:
        chunks = int(online_files[0].split("_of")[1][:2])
        if len(online_files) != chunks:
            raise RuntimeError(f"{len(online_files)} online chunks, expected {chunks}")
        for m in ONLINE_METHODS:
            sums[m] = np.zeros((len(case_key), len(C.SUM_KEYS)))
        for p in online_files:
            with np.load(p) as z:
                rows = [index[k] for k in zip(z["case_date"], z["case_year"].tolist())]
                a, b = int(z["cell_start"]), int(z["cell_stop"])
                for m in ONLINE_METHODS:
                    sums[m][rows] += z[f"sums_{m}"]
                    cell_sse[m][a:b] += z[f"sse_{m}"]
                    cell_se[m][a:b] += z[f"se_{m}"]
                    cell_n[m][a:b] += len(rows)
    methods = [m for m in CELL_METHODS + ONLINE_METHODS if m in sums]
    years = np.array([y for _, y in case_key])
    season = np.array([C.SEASON[C.hindcast_month(d)] for d, _ in case_key])
    groups = [("all", np.ones(len(years), bool)), ("2006-2021", years > min(C.YEARS))] + \
             [(s, (season == s) & (years > min(C.YEARS))) for s in ("DJF", "MAM", "JJA", "SON")] + \
             [(str(y), years == y) for y in sorted(set(years))]  # fmt: skip
    rows = []
    for g, sel in groups:
        for m in methods:
            own = sel & (sums[m][:, 0] > 0)  # the cases this method scores
            s = sums[m][own].sum(0)
            if s[0] <= 0:
                continue
            clim = C.stats(sums["climatology"][own].sum(0))["rmse"]
            st = C.stats(s)
            rows.append({"group": g, "method": m, **{k: f"{v:.4f}" for k, v in st.items()},
                         "skill_vs_climatology": f"{1 - st['rmse'] / clim:.4f}"})  # fmt: skip
    with open(root / "GROUP1_METRICS.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    np.savez_compressed(root / "GROUP1_CELL_MAPS.npz", lat=np.load(C.COLUMNS / "lat.npy"), lon=np.load(C.COLUMNS / "lon.npy"),
                        **{f"rmse_{m}": np.sqrt(cell_sse[m] / np.maximum(cell_n[m], 1)).astype(np.float32) for m in methods},
                        **{f"bias_{m}": (cell_se[m] / np.maximum(cell_n[m], 1)).astype(np.float32) for m in methods})  # fmt: skip
    get = {(r["group"], r["method"]): r for r in rows}
    print(
        f"Group 1 bias correction, {C.TAG} table, out of fold. Ranked on 2006-2021 (cases every method scores)"
    )
    print(
        f"{'method':18s} {'RMSE':>7s} {'MAE':>7s} {'bias':>7s} {'r':>6s} {'skill':>7s}  RMSE DJF / MAM / JJA / SON"
    )
    for m in sorted(methods, key=lambda m: float(get[("2006-2021", m)]["rmse"])):
        r = get[("2006-2021", m)]
        seas = " / ".join(
            f"{float(get[(s, m)]['rmse']):.2f}" for s in ("DJF", "MAM", "JJA", "SON")
        )
        print(f"{m:18s} {float(r['rmse']):7.3f} {float(r['mae']):7.3f} {float(r['bias']):+7.3f} "
              f"{float(r['r']):6.3f} {float(r['skill_vs_climatology']):+7.3f}  {seas}")  # fmt: skip
    (root / "GROUP1_MANIFEST.json").write_text(json.dumps({"table": C.TABLE, "folds": C.FOLDS, "wet_mm_week": WET,
                                                           "lag_days": LAG_DAYS, "rolling_years": ROLL_YEARS,
                                                           "caveat_mbc_abc": "uses year-excluded MBC factors (later years included); not live-reproducible",
                                                           "methods": methods}, indent=1))  # fmt: skip
    print(f"PASS group 1 report: {root / 'GROUP1_METRICS.csv'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cell", "online", "report"])
    ap.add_argument("--month", type=int)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--chunks", type=int, default=16)
    a = ap.parse_args()
    if a.mode == "cell":
        run_cell(a.month, a.fold)
    elif a.mode == "online":
        run_online(a.chunk, a.chunks)
    else:
        report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
