#!/usr/bin/env python3
"""Group 2a, part 2: linear post-processing of the MBC residual, fitted AND scored from the
summed statistics of the one-pass gram (no further reads of the 315 GB table).

    python -m calib.group2a_linear            # one job, a few minutes

Target: the residual r = truth - MBC. Forecast: MBC + intercept + X beta (not clipped at 0 here:
scores are exact quadratic forms of the sums; clipping is applied in the later prediction pass).
Every model is fitted on the training years of each outer fold; its setting (penalty, number of
components) is chosen by leave-one-block-out over the five training blocks (inner folds), using
the same sums. Inputs are standardised with the training sums; the intercept is not penalised.

  2.2  ols_119            least squares on all 119 inputs
  2.3  ridge_24           ridge on the 24 operational inputs (comparison)
       ridge_119          ridge on all 119 inputs
       ridge_119_season   ridge on 119, one model per season (DJF, MAM, JJA, SON)
       ridge_119_country  ridge on 119, one model per country (the 52 case-level inputs can then act
                          differently by region instead of shifting the whole domain at once)
  2.4  lasso_119          L1 path; reports how often each driver is kept across the six folds
  2.5  enet_119           elastic net, mixing 0.2 / 0.5 / 0.8
  2.6  pcr_119            principal component regression, number of components chosen
  2.12 persist_g4         ridge on MBC, raw ECMWF and the G4 components (antecedent rain and land)
       mbc                reference (beta = 0)
Outputs in calibration/group2a_full/linear/: LINEAR_METRICS.csv (by period, season, year,
country), LASSO_SELECTION.csv, and the chosen settings per fold.
"""

from __future__ import annotations

import csv
import json
import sys

import numpy as np

from calib import common as C

try:
    from numba import njit
except ImportError:  # pure-numpy fallback (slower)

    def njit(f=None, **_):
        return f if f is not None else (lambda g: g)


RIDGE_GRID = np.logspace(-6, 1, 15)
LASSO_STEPS = np.logspace(0, -4, 20)
ENET_MIX = (0.2, 0.5, 0.8)
PCR_K = (1, 2, 5, 10, 20, 30, 40, 60, 80, 100, 119)
SEASONS = ("DJF", "MAM", "JJA", "SON")


# ---------------------------------------------------------------- data
def load():
    Gs, meta = [], None
    for month in range(1, 13):
        with np.load(
            C.out_dir("group2a") / "gram" / f"gram_m{month:02d}.npz", allow_pickle=False
        ) as z:
            m = {"years": [int(y) for y in z["years"]], "regions": [int(r) for r in z["regions"]],
                 "zcols": [str(c) for c in z["zcols"]], "names": [str(n) for n in z["region_names"]]}  # fmt: skip
            if meta is None:
                meta = m
            elif m["zcols"] != meta["zcols"] or m["regions"] != meta["regions"]:
                raise RuntimeError(f"month {month}: columns or regions differ")
            G = np.zeros((len(C.YEARS), len(meta["regions"])) + z["G"].shape[2:])
            for i, y in enumerate(m["years"]):
                G[C.YEARS.index(y)] = z["G"][
                    i
                ]  # a month may miss a year (late-December cases)
            Gs.append(G)
    return np.stack(Gs), meta  # (12 months, 17 years, regions, P, P)


# ---------------------------------------------------------------- fitting from sums
@njit(cache=True)
def coord_descent(R, c, lam, mix, beta, sweeps=500, tol=1e-7):
    p = c.shape[0]
    for _ in range(sweeps):
        delta = 0.0
        for j in range(p):
            rho = c[j] - (R[j] @ beta) + R[j, j] * beta[j]
            z = abs(rho) - lam * mix
            new = 0.0 if z <= 0 else np.sign(rho) * z / (R[j, j] + lam * (1.0 - mix))
            delta = max(delta, abs(new - beta[j]))
            beta[j] = new
        if delta < tol:
            break
    return beta


def moments(G, S, t):
    """Weighted means, correlation of the inputs S, and their standardised covariance with r = Z t."""
    n = G[0, 0]
    mean = G[0, S] / n
    Sxx = G[np.ix_(S, S)] / n - np.outer(mean, mean)
    sd = np.sqrt(np.maximum(np.diag(Sxx), 1e-12))
    R = Sxx / np.outer(sd, sd)
    mr = G[0] @ t / n
    c = (G[S] @ t / n - mean * mr) / sd
    return n, mean, sd, R, mr, c


def fit(G, S, t, kind, param):
    """Error coefficients d (forecast error = Z d) of one model fitted on the sums G."""
    _, mean, sd, R, mr, c = moments(G, S, t)
    p = len(S)
    if kind == "ridge":
        bs = np.linalg.solve(R + param * np.eye(p), c)
    elif kind == "ols":
        bs = np.linalg.lstsq(R, c, rcond=1e-10)[0]
    elif kind in ("lasso", "enet"):
        lam_max = np.max(np.abs(c))
        mix = 1.0 if kind == "lasso" else param[0]
        lam = lam_max * (param if kind == "lasso" else param[1]) / max(mix, 1e-3)
        bs = coord_descent(R, c, float(lam), float(mix), np.zeros(p))
    elif kind == "pcr":
        vals, vecs = np.linalg.eigh(R)
        order = np.argsort(vals)[::-1][: min(param, p)]
        V, L = vecs[:, order], np.maximum(vals[order], 1e-12)
        bs = V @ ((V.T @ c) / L)
    else:
        raise ValueError(kind)
    beta = bs / sd
    d = -t.copy()
    d[0] += mr - mean @ beta
    d[S] += beta
    return d, bs


def sse(G, d):
    return float(d @ G @ d)


def grid_for(kind):
    if kind == "ridge":
        return list(RIDGE_GRID)
    if kind == "lasso":
        return list(LASSO_STEPS)
    if kind == "enet":
        return [(m, s) for m in ENET_MIX for s in LASSO_STEPS]
    if kind == "pcr":
        return list(PCR_K)
    return [None]


def choose(Gyears, train_blocks, S, t, kind):
    """Inner leave-one-block-out over the training blocks; returns the best setting."""
    best, best_err = None, np.inf
    for param in grid_for(kind):
        err = 0.0
        for hold in train_blocks:
            fit_blocks = [b for b in train_blocks if b != hold]
            Gfit = sum(Gyears[y] for b in fit_blocks for y in b)
            d, _ = fit(Gfit, S, t, kind, param)
            err += sum(sse(Gyears[y], d) for y in hold)
        if err < best_err:
            best, best_err = param, err
    return best


# ---------------------------------------------------------------- run
def run(scheme: str = "block") -> None:
    FOLDS = C.folds(scheme)
    G, meta = load()
    zc = meta["zcols"]
    P = len(zc)
    t = np.zeros(P)
    t[zc.index("truth")] = 1.0
    t[zc.index("MBC_forecast_mmweek")] = -1.0
    inputs = zc[1:-1]
    base24 = inputs[:24]
    g4 = ["MBC_forecast_mmweek", "X_mean_mmweek"] + [
        c for c in inputs if c.startswith("G4_")
    ]
    idx = {c: i for i, c in enumerate(zc)}
    sets = {
        "119": [idx[c] for c in inputs],
        "24": [idx[c] for c in base24],
        "g4": [idx[c] for c in g4],
    }
    methods = {  # name: (feature set, kind, split)
        "ols_119": ("119", "ols", None), "ridge_24": ("24", "ridge", None), "ridge_119": ("119", "ridge", None),
        "ridge_119_season": ("119", "ridge", "season"), "ridge_119_country": ("119", "ridge", "country"),
        "lasso_119": ("119", "lasso", None), "enet_119": ("119", "enet", None), "pcr_119": ("119", "pcr", None),
        "persist_g4": ("g4", "ridge", None),
    }  # fmt: skip
    season_of_month = [C.SEASON[m] for m in range(1, 13)]
    regions = meta["regions"]
    nyear = len(C.YEARS)

    def gram_by_year(month_sel, region_sel):
        Gm = G[np.ix_(month_sel, range(nyear), region_sel)].sum(
            axis=(0, 2)
        )  # (years, P, P)
        return {y: Gm[i] for i, y in enumerate(C.YEARS)}

    all_m, all_r = list(range(12)), list(range(len(regions)))
    # d[name][fold][key] -> error coefficients; key = None, a season or a region index
    D, settings, lasso_keep = {}, {}, np.zeros(len(inputs))
    lasso_coef = np.zeros(len(inputs))
    for name, (fs, kind, split) in methods.items():
        D[name], settings[name] = {}, {}
        keys = (
            [None] if split is None else (list(SEASONS) if split == "season" else all_r)
        )
        for k, test_block in enumerate(FOLDS):
            train_blocks = [b for b in FOLDS if b != test_block]
            D[name][k], settings[name][k] = {}, {}
            for key in keys:
                msel = [
                    m
                    for m in all_m
                    if key is None or split != "season" or season_of_month[m] == key
                ]
                rsel = [key] if split == "country" else all_r
                Gy = gram_by_year(msel, rsel)
                param = choose(Gy, train_blocks, sets[fs], t, kind)
                Gtrain = sum(Gy[y] for b in train_blocks for y in b)
                d, bs = fit(Gtrain, sets[fs], t, kind, param)
                D[name][k][key] = d
                settings[name][k][str(key)] = (
                    param if not isinstance(param, tuple) else list(param)
                )
                if name == "lasso_119":
                    lasso_keep += np.abs(bs) > 1e-10
                    lasso_coef += bs
        print(
            f"fitted {name}: settings per fold {[settings[name][k] for k in range(len(FOLDS))][:2]} ...",
            flush=True,
        )

    # ---------------- scores: quadratic forms on the held-out strata
    fold_of_year = {y: k for k, b in enumerate(FOLDS) for y in b}
    u = np.zeros(P)
    u[zc.index("truth")] = 1.0
    names = ["mbc"] + list(methods)

    def d_for(name, year, month, region):
        if name == "mbc":
            return -t
        split = methods[name][2]
        key = (
            None
            if split is None
            else (season_of_month[month] if split == "season" else region)
        )
        return D[name][fold_of_year[year]][key]

    # per stratum (month, year, region): 8 sums (no MAE: not a quadratic form)
    sums = {n: np.zeros((12, nyear, len(regions), 8)) for n in names}
    for mi in range(12):
        for yi, y in enumerate(C.YEARS):
            for ri in range(len(regions)):
                Gs = G[mi, yi, ri]
                if Gs[0, 0] <= 0:
                    continue
                for n in names:
                    d = d_for(n, y, mi, ri)
                    g = d + u  # forecast coefficients
                    sums[n][mi, yi, ri] = (Gs[0, 0], d @ Gs @ d, Gs[0] @ d, Gs[0] @ g, Gs[0] @ u,
                                           g @ Gs @ g, u @ Gs @ u, g @ Gs @ u)  # fmt: skip

    def stats(s):
        w, sse_, se, sf, so, sff, soo, sfo = s
        mf, mo = sf / w, so / w
        r = (sfo / w - mf * mo) / np.sqrt(
            max(sff / w - mf * mf, 1e-12) * max(soo / w - mo * mo, 1e-12)
        )
        return np.sqrt(sse_ / w), se / w, r

    groups = [("2005-2021", all_m, list(range(nyear)), all_r),
              ("2006-2021", all_m, list(range(1, nyear)), all_r)]  # fmt: skip
    groups += [
        (s, [m for m in all_m if season_of_month[m] == s], list(range(1, nyear)), all_r)
        for s in SEASONS
    ]
    groups += [(str(y), all_m, [i], all_r) for i, y in enumerate(C.YEARS)]
    groups += [(f"country:{meta['names'][r - 1] if 0 < r <= len(meta['names']) else r}", all_m, list(range(1, nyear)), [ri])
               for ri, r in enumerate(regions)]  # fmt: skip
    rows = []
    for gname, ms, ys, rs in groups:
        for n in names:
            s = sums[n][np.ix_(ms, ys, rs)].sum(axis=(0, 1, 2))
            if s[0] <= 0:
                continue
            rmse, bias, r = stats(s)
            rows.append(
                {
                    "group": gname,
                    "method": n,
                    "rmse": f"{rmse:.4f}",
                    "bias": f"{bias:.4f}",
                    "r": f"{r:.4f}",
                }
            )
    out = C.out_dir("group2a") / ("linear" if scheme == "block" else f"linear_{scheme}")
    out.mkdir(exist_ok=True)
    with open(out / "LINEAR_METRICS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    order = np.argsort(-lasso_keep)
    with open(out / "LASSO_SELECTION.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input", f"folds_kept_of_{len(FOLDS)}", "mean_standardised_coef"])
        for j in order:
            w.writerow(
                [inputs[j], int(lasso_keep[j]), f"{lasso_coef[j] / len(FOLDS):.5f}"]
            )
    # error coefficients of every fitted model, for the prediction pass (forecast = Z (d + u), clipped)
    np.savez_compressed(out / "LINEAR_COEFS.npz", zcols=np.array(zc), regions=np.array(regions), scheme=scheme,
                        folds=np.array([",".join(map(str, b)) for b in FOLDS]),
                        **{f"{n}|{k}|{key}": D[n][k][key] for n in D for k in D[n] for key in D[n][k]})  # fmt: skip
    (out / "LINEAR_SETTINGS.json").write_text(
        json.dumps(settings, indent=1, default=str)
    )
    get = {(r["group"], r["method"]): r for r in rows}
    print(
        f"\nGroup 2a linear models on the MBC residual, {C.TAG} table, out of fold (unclipped)"
    )
    print(
        f"{'method':18s} {'RMSE 06-21':>10s} {'vs MBC':>8s} {'bias':>7s} {'r':>6s}   RMSE DJF / MAM / JJA / SON"
    )
    ref = float(get[("2006-2021", "mbc")]["rmse"])
    for n in sorted(names, key=lambda n: float(get[("2006-2021", n)]["rmse"])):
        r = get[("2006-2021", n)]
        seas = " / ".join(f"{float(get[(s, n)]['rmse']):.2f}" for s in SEASONS)
        print(f"{n:18s} {float(r['rmse']):10.3f} {float(r['rmse']) - ref:+8.3f} {float(r['bias']):+7.3f} "
              f"{float(r['r']):6.3f}   {seas}")  # fmt: skip
    yrs = [str(y) for y in C.YEARS[1:]]
    best = min(
        (n for n in names if n != "mbc"),
        key=lambda n: float(get[("2006-2021", n)]["rmse"]),
    )
    wins = sum(
        float(get[(y, best)]["rmse"]) < float(get[(y, "mbc")]["rmse"]) for y in yrs
    )
    print(f"\nbest: {best}; beats MBC in {wins} of {len(yrs)} years (2006-2021)")
    print(
        f"lasso keeps (of {len(FOLDS)} folds):",
        ", ".join(f"{inputs[j]} {int(lasso_keep[j])}" for j in order[:12]),
    )
    print(f"PASS linear report: {out / 'LINEAR_METRICS.csv'}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=["block", "loyo"], default="block")
    run(ap.parse_args().scheme)
    sys.exit(0)
