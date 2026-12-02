#!/usr/bin/env python3
"""Group 2b: machine learning on the MBC residual, leave one year out (LOYO).

    python -m calib.group2b prepare                              # once: training cache + LOYO benchmarks
    python -m calib.group2b bench                                # time every learner, estimate the run
    python -m calib.group2b tune --study lightgbm_B              # Optuna (several workers may share a study)
    python -m calib.group2b fit --study lightgbm_B --year 2010   # one LOYO fit (skips if done)
    python -m calib.group2b score                                # metrics on the sample's held-out rows
    python -m calib.group2b predict --month 1                    # every model on every mask cell
    python -m calib.group2b report_full                          # metrics on all 205,600 cells

Studies (learner_arm): 2.14 gradient boosting catboost / lightgbm / xgboost with arm A (the 24
operational inputs) and arm B (all 119); 2.13 rf_B (random forest); 2.15 svr_B (approximate:
Nystroem RBF features + linear SVR on a subsample); 2.16 mlp_B (sklearn MLP).

Target: truth - MBC (the residual). Forecast = max(MBC + prediction, 0).

Data: training uses the row sample written by group 2a's statistics pass (every 64th mask cell,
all 3,148 cases, all columns: about 10 million rows). `prepare` stores it once as one .npy that
every job memory-maps. The full table (647 million rows) is read once more, by `predict`.

Leave one year out: for each year Y of 2005-2021 a model is fitted on the other 16 years minus the
cases that start within 14 days of Y (week-2 windows cross New Year). Y's rows are given to the
learner only to RECORD the learning curve: no early stopping and no best-iteration choice on Y
(CatBoost use_best_model=False). Tree counts and epochs come from tuning.

Benchmarks on the same rows, also LOYO: climatology (cell x month mean of the other years), raw
ECMWF, MBC, 2.1 mos_raw (per-cell regression on raw ECMWF), and the group 2a linear models
(calib.group2a_linear --scheme loyo; coefficients applied, then clipped at 0).

Tuning: Optuna TPE, one study per learner x arm, journal-file storage (safe for several workers),
the same trial cap and time limit for every study; objective = RMSE over three year-block inner
folds (2005-10, 2011-16, 2017-21) on a 2-million-row subsample. Tuning sees all of 2005-2021, so
the clean final test is 2022-2024.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
import warnings
from datetime import date as Date

import numpy as np

from calib import common as C

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

STUDIES = ("catboost_A", "catboost_B", "lightgbm_A", "lightgbm_B", "xgboost_A", "xgboost_B",
           "rf_B", "svr_B", "mlp_B")  # fmt: skip
PURGE_DAYS = 14
TUNE_BLOCKS = ((2005, 2006, 2007, 2008, 2009, 2010), (2011, 2012, 2013, 2014, 2015, 2016),
               (2017, 2018, 2019, 2020, 2021))  # fmt: skip
TUNE_ROWS = int(os.environ.get("G2B_TUNE_ROWS", "2000000"))
SUB_ROWS = {"rf": 3_000_000, "svr": 400_000, "mlp": 4_000_000}  # learners that cannot take 10M rows
THRESHOLDS = (1.0, 10.0, 25.0, 50.0)
THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "32"))
SEED = 20261202


def root():
    d = C.out_dir("group2b")
    for sub in ("cache", "models", "curves", "pred_sample", "optuna", "pred"):
        (d / sub).mkdir(exist_ok=True)
    return d


def split_study(study):
    learner, arm = study.rsplit("_", 1)
    return learner, arm


def case_ordinal(date, year):
    """Day number of a hindcast start: the month-day of the model date in the hindcast year."""
    mo, dy = int(date[5:7]), int(date[8:10])
    return Date(int(year), mo, min(dy, 28) if mo == 2 else dy).toordinal()


# ---------------------------------------------------------------- linear LOYO coefficients
def load_linear():
    """zcols, regions and {name: {(year, key): forecast coefficients}} from group2a_linear --scheme loyo."""
    path = C.out_dir("group2a") / "linear_loyo" / "LINEAR_COEFS.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run python -m calib.group2a_linear --scheme loyo first")
    with np.load(path, allow_pickle=False) as z:
        zcols = [str(c) for c in z["zcols"]]
        regions = [int(r) for r in z["regions"]]
        folds = [tuple(int(y) for y in str(f).split(",")) for f in z["folds"]]
        u = np.zeros(len(zcols))
        u[zcols.index("truth")] = 1.0
        lin = {}
        for k in z.files:
            if "|" not in k:
                continue
            name, fold, key = k.split("|")
            (year,) = folds[int(fold)]
            lin.setdefault(name, {})[(year, key)] = z[k] + u  # forecast = Z (d + u)
    return zcols, regions, lin


def linear_forecast(lin, name, year, month, region_idx, Zin):
    """Clipped forecast of linear model `name` for rows Zin (rows x inputs, in zcols order)."""
    keys = {k for (_, k) in lin[name]}
    if keys == {"None"}:
        key = np.full(len(Zin), "None", object)
    elif "DJF" in keys:
        key = np.full(len(Zin), C.SEASON[month], object)
    else:
        key = np.asarray(region_idx).astype(str).astype(object)
    out = np.empty(len(Zin))
    for k in np.unique(key):
        sel = key == k
        g = lin[name][(year, k)]
        out[sel] = g[0] + Zin[sel] @ g[1:-1]
    return np.maximum(out, 0)


# ---------------------------------------------------------------- prepare
def smoke_test():
    """Fail early (before 18 tuning and 153 fit jobs) if Optuna's journal storage or a learner is broken."""
    import tempfile

    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    with tempfile.TemporaryDirectory(dir=root()) as tmp:
        st = optuna.create_study(storage=JournalStorage(JournalFileBackend(os.path.join(tmp, "smoke.log"))))
        st.optimize(lambda tr: tr.suggest_float("x", 0, 1) ** 2, n_trials=2)
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(2000, 5)).astype(np.float32), rng.normal(size=2000)
    for learner in ("catboost", "lightgbm", "xgboost", "rf", "svr", "mlp"):
        q = default_params(learner)
        q.update({k: 5 for k in ("iterations", "n_estimators") if k in q})
        q.update({"epochs": 1, "n_components": 50} if learner in ("mlp", "svr") else {})
        q = {k: v for k, v in q.items() if not (learner == "svr" and k == "epochs")}
        fit_learner(learner, q, X, y, np.ones(2000), X[:100], y[:100], np.ones(100))
    print(f"smoke test passed: optuna {optuna.__version__} journal storage and all six learners", flush=True)


def prepare():
    """Write the training cache (one .npy) and the LOYO benchmark forecasts for the sample rows."""
    smoke_test()
    d = root() / "cache"
    if (d / "meta.npz").is_file():
        print("skip prepare: cache exists")
        return
    zcols, regions, lin = load_linear()
    parts, cols = [], None
    for month in range(1, 13):
        with np.load(C.out_dir("group2a") / "gram" / f"sample_m{month:02d}.npz", allow_pickle=False) as z:
            cols = [str(c) for c in z["columns"]]
            if zcols[1:-1] != cols[2:]:
                raise RuntimeError("linear coefficients and the table have different inputs")
            case, cells = z["case"], np.asarray(z["cell"])
            dates, cyears = [str(x) for x in z["case_date"]], [int(x) for x in z["case_year"]]
            if len(case) != len(cells) * len(dates):
                raise RuntimeError(f"month {month}: sample rows are not cases x cells")
            rows = np.asarray(z["rows"], np.float32)
            country = np.asarray(z["country"])
        ridx = np.searchsorted(regions, country)
        year = np.array(cyears, np.int16)[case]
        day = np.array([case_ordinal(dt, y) for dt, y in zip(dates, cyears)], np.int32)[case]
        cell = np.tile(cells, len(dates))
        rreg = np.tile(ridx, len(dates))
        # 2.1 mos_raw and climatology, LOYO, per cell, from the extracted columns
        arr, _, ccases = C.load_month_columns(month)
        pos = {k: i for i, k in enumerate(ccases)}
        order = np.array([pos[(dt, y)] for dt, y in zip(dates, cyears)])
        O = np.asarray(arr["truth"][:, cells], np.float64)[order]  # (cases x sample cells)
        F = np.asarray(arr["raw"][:, cells], np.float64)[order]
        if not np.allclose(O.ravel(), rows[:, cols.index("truth")], atol=1e-3):
            raise RuntimeError(f"month {month}: extracted columns and the sample disagree")
        cy = np.array(cyears)
        clim, mos = np.empty_like(O), np.empty_like(O)
        for y in set(cyears):
            te, tr = cy == y, cy != y
            mo, mf = O[tr].mean(0), F[tr].mean(0)
            b = ((F[tr] - mf) * (O[tr] - mo)).mean(0) / np.maximum(((F[tr] - mf) ** 2).mean(0), 1e-6)
            clim[te] = mo
            mos[te] = np.maximum(mo + b * (F[te] - mf), 0)
        bench = {"climatology": clim.ravel(), "mos_raw": mos.ravel()}
        Zin = rows[:, 2:].astype(np.float64)
        for name in lin:
            f = np.empty(len(rows))
            for y in set(cyears):
                sel = year == y
                f[sel] = linear_forecast(lin, name, y, month, rreg[sel], Zin[sel])
            bench[name] = f
        parts.append({"X": rows, "year": year, "month": np.full(len(rows), month, np.int8), "day": day,
                      "cell": cell.astype(np.int32), **{f"b_{k}": v.astype(np.float32) for k, v in bench.items()}})  # fmt: skip
        print(f"prepare M{month:02d}: {len(rows):,} rows", flush=True)
    np.save(d / "X.npy", np.concatenate([p["X"] for p in parts]))
    keys = [k for k in parts[0] if k != "X"]
    np.savez(d / "meta.npz", columns=np.array(cols), **{k: np.concatenate([p[k] for p in parts]) for k in keys})
    n = sum(len(p["year"]) for p in parts)
    print(f"PASS prepare: {n:,} rows; benchmarks {[k[2:] for k in keys if k.startswith('b_')]}")


_S = None


def sample():
    global _S
    if _S is None:
        d = root() / "cache"
        X = np.load(d / "X.npy", mmap_mode="r")
        with np.load(d / "meta.npz", allow_pickle=False) as z:
            s = {k: z[k] for k in z.files}
        cols = [str(c) for c in s.pop("columns")]
        s.update(cols=cols, X=X, truth=np.asarray(X[:, cols.index("truth")], np.float64),
                 w=np.asarray(X[:, cols.index("coslat")], np.float64),
                 mbc=np.asarray(X[:, cols.index("MBC_forecast_mmweek")], np.float64),
                 raw=np.asarray(X[:, cols.index("X_mean_mmweek")], np.float64))  # fmt: skip
        _S = s
    return _S


def arm_cols(cols, arm):
    inputs = cols[2:]
    if inputs[23] != "atmospheric_PC17" or inputs[6] != "MBC_forecast_mmweek":
        raise RuntimeError("table columns are not in the expected order: arm A (the 24 inputs) would be wrong")
    feats = inputs[:24] if arm == "A" else inputs
    return [cols.index(c) for c in feats]


def take(rows, ix):
    """Rows x the arm's columns, gathered in chunks (no full-width copy of the cache)."""
    X = sample()["X"]
    out = np.empty((len(rows), len(ix)), np.float32)
    for s0 in range(0, len(rows), 1_000_000):
        out[s0 : s0 + 1_000_000] = X[rows[s0 : s0 + 1_000_000]][:, ix]
    return out


def train_rows(year):
    """Rows of the other years, minus cases starting within PURGE_DAYS of year Y."""
    s = sample()
    first, last = Date(year, 1, 1).toordinal(), Date(year, 12, 31).toordinal()
    near = (s["day"] >= first - PURGE_DAYS) & (s["day"] <= last + PURGE_DAYS)
    return np.flatnonzero((s["year"] != year) & ~near)


def bounded(learner, rows, rng):
    n = SUB_ROWS.get(learner)
    if n is None or len(rows) <= n:
        return rows
    return np.sort(rng.choice(rows, size=n, replace=False))


# ---------------------------------------------------------------- learners
def default_params(learner):
    return {
        "catboost": {"iterations": 300, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 8.0, "border_count": 254},
        "lightgbm": {"n_estimators": 800, "num_leaves": 127, "learning_rate": 0.05, "min_child_samples": 200,
                     "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
        "xgboost": {"n_estimators": 800, "max_depth": 8, "learning_rate": 0.05, "subsample": 0.8,
                    "colsample_bytree": 0.8, "reg_lambda": 1.0, "min_child_weight": 50.0},
        "rf": {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 50, "max_features": 0.3, "max_samples": 0.3},
        "svr": {"n_components": 1000, "gamma": 0.01, "C": 0.1, "epsilon": 0.5},
        "mlp": {"hidden": "128-64", "alpha": 1e-4, "learning_rate_init": 1e-3, "batch_size": 4096, "epochs": 20},
    }[learner]  # fmt: skip


def suggest(trial, learner):
    if learner == "catboost":
        return {"iterations": trial.suggest_int("iterations", 200, 1500, step=100),
                "depth": trial.suggest_int("depth", 4, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
                "border_count": trial.suggest_categorical("border_count", [64, 128, 254])}  # fmt: skip
    if learner == "lightgbm":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=100),
                "num_leaves": trial.suggest_int("num_leaves", 15, 511, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 5000, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True)}  # fmt: skip
    if learner == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=100),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 500.0, log=True)}  # fmt: skip
    if learner == "rf":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
                "max_depth": trial.suggest_int("max_depth", 8, 24),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 1000, log=True),
                "max_features": trial.suggest_float("max_features", 0.1, 0.6),
                "max_samples": trial.suggest_float("max_samples", 0.1, 0.5)}  # fmt: skip
    if learner == "svr":
        return {"n_components": trial.suggest_categorical("n_components", [300, 600, 1000, 1500]),
                "gamma": trial.suggest_float("gamma", 1e-4, 0.1, log=True),
                "C": trial.suggest_float("C", 1e-4, 10.0, log=True),
                "epsilon": trial.suggest_float("epsilon", 0.0, 3.0)}  # fmt: skip
    return {"hidden": trial.suggest_categorical("hidden", ["64-32", "128-64", "256-128", "256-128-64"]),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-2, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [1024, 4096, 16384]),
            "epochs": trial.suggest_int("epochs", 5, 40)}  # fmt: skip


def wrmse(pred, y, w):
    e = pred - y
    return float(np.sqrt(np.sum(w * e * e) / np.sum(w)))


def fit_learner(learner, p, X, y, w, Xv=None, yv=None, wv=None, seed=SEED):
    """Fit one model. Returns (model, curve). The evaluation set, if given, is only recorded."""
    have_v = Xv is not None
    if learner == "catboost":
        from catboost import CatBoostRegressor, Pool

        # as the operational model (old repo drivers_v1/cv_catboost.py): RMSE, plain boosting, no bootstrap
        m = CatBoostRegressor(loss_function="RMSE", random_seed=seed, thread_count=THREADS, verbose=0,
                              bootstrap_type="No", boosting_type="Plain", use_best_model=False,
                              allow_writing_files=False, **p)  # fmt: skip
        m.fit(Pool(X, y, weight=w), eval_set=Pool(Xv, yv, weight=wv) if have_v else None)
        r = m.get_evals_result()
        return m, {"train": r.get("learn", {}).get("RMSE", []), "heldout": r.get("validation", {}).get("RMSE", [])}
    if learner in ("lightgbm", "xgboost"):
        ev = [(X, y), (Xv, yv)] if have_v else [(X, y)]
        ew = [w, wv] if have_v else [w]
        if learner == "lightgbm":
            import lightgbm as lgb

            m = lgb.LGBMRegressor(random_state=seed, n_jobs=THREADS, subsample_freq=1, verbose=-1, **p)
            m.fit(X, y, sample_weight=w, eval_set=ev, eval_sample_weight=ew, eval_metric="rmse",
                  eval_names=["train", "heldout"][: len(ev)])  # fmt: skip
            r = m.evals_result_
            return m, {k: list(r.get(k, {}).get("rmse", [])) for k in ("train", "heldout")}
        import xgboost as xgb

        m = xgb.XGBRegressor(tree_method="hist", random_state=seed, n_jobs=THREADS, eval_metric="rmse", **p)
        m.fit(X, y, sample_weight=w, eval_set=ev, sample_weight_eval_set=ew, verbose=False)
        r = m.evals_result()
        return m, {"train": r.get("validation_0", {}).get("rmse", []), "heldout": r.get("validation_1", {}).get("rmse", [])}
    if learner == "rf":
        from sklearn.ensemble import RandomForestRegressor

        m = RandomForestRegressor(n_jobs=THREADS, random_state=seed, **p)
        m.fit(X, y, sample_weight=w)
        curve = {}
        if have_v:  # held-out RMSE as trees are added (recorded only)
            acc, hv = np.zeros(len(yv)), []
            for i, est in enumerate(m.estimators_, 1):
                acc += est.predict(Xv)
                hv.append(wrmse(acc / i, yv, wv))
            curve = {"heldout": hv}
        return m, curve
    if learner == "svr":
        from sklearn.kernel_approximation import Nystroem
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVR

        # approximate RBF-kernel SVR: Nystroem features + linear SVR (squared epsilon-insensitive loss)
        m = make_pipeline(StandardScaler(), Nystroem(gamma=p["gamma"], n_components=p["n_components"], random_state=seed),
                          LinearSVR(C=p["C"], epsilon=p["epsilon"], loss="squared_epsilon_insensitive", dual=False,
                                    max_iter=2000, random_state=seed))  # fmt: skip
        m.fit(X, y, linearsvr__sample_weight=w)
        return m, ({"heldout": [wrmse(m.predict(Xv), yv, wv)]} if have_v else {})
    # mlp: input scaler and target scale from the training rows only; epochs run one by one
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X)
    ysd = float(np.sqrt(np.average((y - np.average(y, weights=w)) ** 2, weights=w))) or 1.0
    Xs = sc.transform(X).astype(np.float32)
    Xvs = sc.transform(Xv).astype(np.float32) if have_v else None
    m = MLPRegressor(hidden_layer_sizes=tuple(int(h) for h in str(p["hidden"]).split("-")), alpha=p["alpha"],
                     learning_rate_init=p["learning_rate_init"], batch_size=p["batch_size"], random_state=seed)  # fmt: skip
    rng = np.random.default_rng(seed)
    mon = rng.choice(len(Xs), size=min(len(Xs), 500_000), replace=False)  # fixed rows for the training curve
    curve = {"train": [], "heldout": []}
    for _ in range(int(p["epochs"])):
        order = rng.permutation(len(Xs))
        for s0 in range(0, len(order), 500_000):
            idx = order[s0 : s0 + 500_000]
            m.partial_fit(Xs[idx], y[idx] / ysd, sample_weight=w[idx])
        curve["train"].append(wrmse(m.predict(Xs[mon]) * ysd, y[mon], w[mon]))
        if have_v:
            curve["heldout"].append(wrmse(m.predict(Xvs) * ysd, yv, wv))
    return {"scaler": sc, "mlp": m, "ysd": ysd}, curve


def predict_with(learner, model, X):
    if learner == "mlp":
        return model["mlp"].predict(model["scaler"].transform(X).astype(np.float32)) * model["ysd"]
    return model.predict(X)


# ---------------------------------------------------------------- bench
def bench():
    """Times every learner at its default settings and scales up to one LOYO fit.

    A warm-up fit first (imports, thread pools), then two sizes (trees or epochs); only the
    difference is scaled, so fixed costs are not multiplied."""
    s = sample()
    rng = np.random.default_rng(1)
    n = min(400_000, len(s["truth"]))
    rows = np.sort(rng.choice(len(s["truth"]), size=n, replace=False))
    y, w = (s["truth"] - s["mbc"])[rows], s["w"][rows]
    ntrain = len(train_rows(2013))
    print(f"bench: {THREADS} threads; fits on {n:,} rows; a LOYO fit trains on ~{ntrain:,} rows", flush=True)
    res = {}
    for study in STUDIES:
        learner, arm = split_study(study)
        X = take(rows, arm_cols(s["cols"], arm))
        p = default_params(learner)
        key = {"catboost": "iterations", "mlp": "epochs"}.get(learner, "n_estimators")
        sizes = (1, 3) if learner == "mlp" else (10, 40)

        def timed(k, p=p, learner=learner, key=key, X=X):
            q = dict(p)
            if learner != "svr":
                q[key] = k
            t0 = time.time()
            fit_learner(learner, q, X, y, w)
            return time.time() - t0

        timed(sizes[0])  # warm-up
        t1, t2 = timed(sizes[0]), timed(sizes[1])
        full = p.get(key, 1) if learner != "svr" else 1
        per = max(t2 - t1, 0.0) / (sizes[1] - sizes[0]) if learner != "svr" else 0.0
        small = t1 + per * (full - sizes[0]) if learner != "svr" else t1
        rows_fit = min(SUB_ROWS.get(learner, ntrain), ntrain)
        est = small * rows_fit / n
        res[study] = {"seconds_small": [t1, t2], "loyo_fit_seconds": est, "rows": rows_fit, key: full}
        size = f", {full} {key}" if learner != "svr" else ""
        print(f"  {study:11s} one LOYO fit ~{est / 60:6.1f} min ({rows_fit:,} rows{size}); "
              f"17 fits ~{17 * est / 3600:5.1f} job-hours", flush=True)  # fmt: skip
    (root() / "BENCH.json").write_text(json.dumps({"threads": THREADS, "train_rows": ntrain, "studies": res}, indent=1))
    print("note: default settings; tuned settings (more or deeper trees, wider networks) can be 2-5x slower.")
    print("PASS bench")


# ---------------------------------------------------------------- tune
def study_handle(study):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = JournalStorage(JournalFileBackend(str(root() / "optuna" / f"{study}.log")))
    return optuna.create_study(study_name=study, storage=storage, direction="minimize", load_if_exists=True,
                               sampler=optuna.samplers.TPESampler(seed=SEED + int(os.environ.get("SLURM_ARRAY_TASK_ID", os.getpid()))),
                               pruner=optuna.pruners.MedianPruner(n_startup_trials=5))  # fmt: skip


def tune(study, trials, timeout):
    import optuna

    learner, arm = split_study(study)
    s = sample()
    ix = arm_cols(s["cols"], arm)
    rng = np.random.default_rng(7)  # the same subsample for every worker and every study
    rows = np.sort(rng.choice(len(s["truth"]), size=min(TUNE_ROWS, len(s["truth"])), replace=False))
    X, ytr = take(rows, ix), (s["truth"] - s["mbc"])[rows]
    truth, mbc, w, yr = s["truth"][rows], s["mbc"][rows], s["w"][rows], s["year"][rows]
    day = s["day"][rows]
    st = study_handle(study)
    st.enqueue_trial(default_params(learner), skip_if_exists=True)  # trial 0: the default / operational settings
    t_start = time.time()

    def objective(trial):
        p = suggest(trial, learner)
        sse = wsum = 0.0
        sub = np.random.default_rng(trial.number)
        for k, block in enumerate(TUNE_BLOCKS):
            te = np.isin(yr, block)
            lo, hi = Date(block[0], 1, 1).toordinal(), Date(block[-1], 12, 31).toordinal()
            near = (day >= lo - PURGE_DAYS) & (day <= hi + PURGE_DAYS)  # same purge as the LOYO fits
            tr = bounded(learner, np.flatnonzero(~te & ~near), sub)
            model, _ = fit_learner(learner, p, X[tr], ytr[tr], w[tr])
            f = np.maximum(mbc[te] + predict_with(learner, model, X[te]), 0)
            sse += float(np.sum(w[te] * (f - truth[te]) ** 2))
            wsum += float(np.sum(w[te]))
            trial.report(np.sqrt(sse / wsum), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        print(f"  trial {trial.number}: RMSE {np.sqrt(sse / wsum):.4f} after {(time.time() - t_start) / 60:.0f} min", flush=True)
        return float(np.sqrt(sse / wsum))

    def enough(study_, _trial):  # the trial cap counts every worker's finished trials
        if len([t for t in study_.trials if t.state.name in ("COMPLETE", "PRUNED")]) >= trials:
            study_.stop()

    if len([t for t in st.trials if t.state.name in ("COMPLETE", "PRUNED")]) < trials:
        st.optimize(objective, timeout=timeout, gc_after_trial=True, callbacks=[enough],
                    catch=(MemoryError, ValueError, RuntimeError, FloatingPointError))
    done = [t for t in st.trials if t.state.name == "COMPLETE"]
    if not done:
        print(f"FAIL tune {study}: no complete trial; the fits will use the default settings")
        return
    print(f"PASS tune {study}: {len(done)} complete trials; best RMSE {st.best_value:.4f}; {st.best_params}")


def best_params(study):
    learner, _ = split_study(study)
    p = default_params(learner)
    if (root() / "optuna" / f"{study}.log").is_file():
        st = study_handle(study)
        done = [t for t in st.trials if t.state.name == "COMPLETE"]
        if done:
            p.update(st.best_params)
            return p, f"optuna ({len(done)} complete trials, inner RMSE {st.best_value:.4f})"
    return p, "DEFAULT (no tuning result)"


# ---------------------------------------------------------------- LOYO fit
def fit_year(study, year):
    learner, arm = split_study(study)
    tag = f"{study}_{year}"
    done = root() / "pred_sample" / f"{tag}.npz"
    if done.is_file():
        print(f"skip {tag}: already fitted")
        return
    s = sample()
    ix = arm_cols(s["cols"], arm)
    tr = bounded(learner, train_rows(year), np.random.default_rng(year))
    te = np.flatnonzero(s["year"] == year)
    y = s["truth"] - s["mbc"]
    p, source = best_params(study)
    if source.startswith("DEFAULT") and os.environ.get("G2B_ALLOW_DEFAULT") != "1":
        raise RuntimeError(f"{study}: no tuning result; set G2B_ALLOW_DEFAULT=1 to fit with the default settings")
    t0 = time.time()
    Xte = take(te, ix)
    model, curve = fit_learner(learner, p, take(tr, ix), y[tr], s["w"][tr], Xte, y[te], s["w"][te])
    fit_s = time.time() - t0
    with open(root() / "models" / f"{tag}.pkl", "wb") as f:
        pickle.dump({"model": model, "learner": learner, "arm": arm, "year": year, "params": p}, f)
    (root() / "curves" / f"{tag}.json").write_text(json.dumps({"params": p, "source": source, "fit_seconds": fit_s,
                                                               "train_rows": len(tr), **curve}))  # fmt: skip
    np.savez_compressed(done, rows=te, pred=predict_with(learner, model, Xte).astype(np.float32))
    print(f"PASS fit {tag}: {len(tr):,} rows, {fit_s / 60:.1f} min, params {source}", flush=True)


# ---------------------------------------------------------------- metrics
SUMS = ["w", "sse", "sae", "se", "sf", "so", "sff", "soo", "sfo", "sfaoa", "sfafa", "soaoa"] + [
    f"{k}{t:g}" for t in THRESHOLDS for k in ("hit", "miss", "fal")]  # fmt: skip


def sums_vec(f, o, w, clim):
    """The weighted sums every score needs (1-D arrays over rows or cells)."""
    f, o, w, clim = (np.asarray(a, np.float64) for a in (f, o, w, clim))
    e, fa, oa = f - o, f - clim, o - clim
    out = [w.sum(), np.dot(w, e * e), np.dot(w, np.abs(e)), np.dot(w, e), np.dot(w, f), np.dot(w, o), np.dot(w, f * f),
           np.dot(w, o * o), np.dot(w, f * o), np.dot(w, fa * oa), np.dot(w, fa * fa), np.dot(w, oa * oa)]  # fmt: skip
    for t in THRESHOLDS:
        fy, oy = f >= t, o >= t
        out += [w[fy & oy].sum(), w[~fy & oy].sum(), w[fy & ~oy].sum()]
    return np.array(out)


def from_sums(s):
    d = dict(zip(SUMS, s))
    W = d["w"]
    mf, mo = d["sf"] / W, d["so"] / W
    sf = np.sqrt(max(d["sff"] / W - mf * mf, 1e-12))
    so = np.sqrt(max(d["soo"] / W - mo * mo, 1e-12))
    r = (d["sfo"] / W - mf * mo) / (sf * so)
    out = {"rmse": np.sqrt(d["sse"] / W), "mae": d["sae"] / W, "bias": d["se"] / W, "r": r,
           "acc": d["sfaoa"] / np.sqrt(max(d["sfafa"] * d["soaoa"], 1e-12)),
           "msess_clim": 1 - d["sse"] / max(d["soaoa"], 1e-12),
           "kge": 1 - np.sqrt((r - 1) ** 2 + (sf / so - 1) ** 2 + (mf / max(mo, 1e-12) - 1) ** 2)}  # fmt: skip
    for t in THRESHOLDS:
        h, m, fa = d[f"hit{t:g}"], d[f"miss{t:g}"], d[f"fal{t:g}"]
        rand = (h + m) * (h + fa) / W
        out[f"pod{t:g}"] = h / max(h + m, 1e-12)
        out[f"far{t:g}"] = fa / max(h + fa, 1e-12)
        out[f"ets{t:g}"] = (h - rand) / max(h + m + fa - rand, 1e-12)
        out[f"fbias{t:g}"] = (h + fa) / max(h + m, 1e-12)
    return {k: float(v) for k, v in out.items()}


def periods(year, month):
    seas = np.array([C.SEASON[m] for m in range(1, 13)])[np.asarray(month, int) - 1]
    p = {"2005-2021": np.ones(len(year), bool), "2006-2021": year > 2005}
    for sname in ("DJF", "MAM", "JJA", "SON"):
        p[sname] = (seas == sname) & (year > 2005)
    for y in C.YEARS:
        p[str(y)] = year == y
    return p


def write_table(path, title, per_model, period_masks):
    """per_model[name] = (units x len(SUMS)); period_masks select units. Prints and saves the table."""
    rows = []
    for pname, sel in period_masks.items():
        mbc = from_sums(per_model["mbc"][sel].sum(0))
        for n, S in per_model.items():
            m = from_sums(S[sel].sum(0))
            m["msess_mbc"] = 1 - m["rmse"] ** 2 / mbc["rmse"] ** 2
            rows.append({"period": pname, "model": n, **{k: f"{v:.4f}" for k, v in m.items()}})
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    get = {(r["period"], r["model"]): r for r in rows}
    print(title)
    print(f"{'model':20s} {'RMSE':>7s} {'MAE':>6s} {'bias':>6s} {'r':>6s} {'ACC':>6s} {'SSclim':>7s} {'SSmbc':>7s} "
          f"{'KGE':>6s} {'ETS10':>6s} {'ETS25':>6s} {'win':>5s}  RMSE DJF/MAM/JJA/SON")  # fmt: skip
    for n in sorted(per_model, key=lambda n: float(get[("2006-2021", n)]["rmse"])):
        r = get[("2006-2021", n)]
        seas = "/".join(f"{float(get[(x, n)]['rmse']):.2f}" for x in ("DJF", "MAM", "JJA", "SON"))
        wins = sum(float(get[(str(y), n)]["rmse"]) < float(get[(str(y), "mbc")]["rmse"]) for y in C.YEARS[1:])
        print(f"{n:20s} {float(r['rmse']):7.3f} {float(r['mae']):6.3f} {float(r['bias']):+6.2f} {float(r['r']):6.3f} "
              f"{float(r['acc']):6.3f} {float(r['msess_clim']):+7.3f} {float(r['msess_mbc']):+7.3f} {float(r['kge']):6.3f} "
              f"{float(r['ets10']):6.3f} {float(r['ets25']):6.3f} {wins:2d}/16  {seas}")  # fmt: skip
    print("(2006-2021; win = years with lower RMSE than MBC; SS = MSE skill score vs climatology / vs MBC)")


PAIRS = [("catboost_A", "catboost_B"), ("lightgbm_A", "lightgbm_B"), ("xgboost_A", "xgboost_B"),
         ("mbc", "catboost_A"), ("ridge_119_country", "catboost_B"), ("ridge_119_country", "lightgbm_B"),
         ("mos_raw", "catboost_B")]  # fmt: skip


def bootstrap(per_model, unit_year, label):
    """Year-block bootstrap of RMSE(b) - RMSE(a) on 2006-2021, for each (a, b) pair."""
    rng = np.random.default_rng(2026)
    yrs = list(C.YEARS[1:])
    res = {}
    for a, b in PAIRS:
        if a not in per_model or b not in per_model:
            continue
        per = {}
        for y in yrs:
            sel = unit_year == y
            per[y] = (per_model[a][sel, 1].sum(), per_model[b][sel, 1].sum(), per_model[a][sel, 0].sum())
        d = []
        for _ in range(2000):
            pick = rng.choice(yrs, size=len(yrs), replace=True)
            sa, sb, sw = (sum(per[y][i] for y in pick) for i in range(3))
            d.append(np.sqrt(sb / sw) - np.sqrt(sa / sw))
        wins = int(sum(per[y][1] < per[y][0] for y in yrs))
        res[f"{b} - {a}"] = [float(np.mean(d)), *map(float, np.percentile(d, [2.5, 97.5])), wins]
    print(f"\n{label} (RMSE difference, 95% year-block bootstrap, 2006-2021; years the first named wins, of 16):")
    for k, (m, lo, hi, wins) in res.items():
        print(f"  {k:30s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {wins}/16")
    return res


def complete(study, folder, suffix):
    have = sum((root() / folder / f"{study}_{y}{suffix}").is_file() for y in C.YEARS)
    return have == len(C.YEARS), have


def print_sources():
    for study in STUDIES:
        p = root() / "curves" / f"{study}_2013.json"
        if p.is_file():
            print(f"  {study:11s} params: {json.loads(p.read_text())['source']}")


# ---------------------------------------------------------------- score on the sample
def score():
    s = sample()
    n = len(s["truth"])
    fc = {"mbc": s["mbc"], "raw": s["raw"]}
    fc.update({k[2:]: s[k].astype(np.float64) for k in s if k.startswith("b_")})
    for study in STUDIES:
        ok, have = complete(study, "pred_sample", ".npz")
        if not ok:
            if have:
                print(f"NOT SCORED {study}: {have}/17 years fitted")
            continue
        arr = np.full(n, np.nan)
        for y in C.YEARS:
            with np.load(root() / "pred_sample" / f"{study}_{y}.npz") as z:
                arr[z["rows"]] = z["pred"]
        fc[study] = np.maximum(s["mbc"] + arr, 0)
    # one unit = the sample rows of one case
    unit = s["day"].astype(np.int64) * 13 + s["month"]
    uniq, inv = np.unique(unit, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    first = order[bounds[:-1]]
    uy, um = s["year"][first].astype(int), s["month"][first].astype(int)
    clim = fc["climatology"]
    per_model = {}
    for name, f in fc.items():
        S = np.empty((len(uniq), len(SUMS)))
        for u in range(len(uniq)):
            r = order[bounds[u] : bounds[u + 1]]
            S[u] = sums_vec(f[r], s["truth"][r], s["w"][r], clim[r])
        per_model[name] = S
    write_table(root() / "SAMPLE_METRICS.csv", "Group 2b on the sample's held-out rows (every 64th cell), leave one year out",
                per_model, periods(uy, um))  # fmt: skip
    res = bootstrap(per_model, uy, "Paired comparisons")
    (root() / "SAMPLE_BOOTSTRAP.json").write_text(json.dumps(res, indent=1))
    print_sources()
    print("note: tuning saw every year 2005-2021; 2022-2024 is the clean test.")
    print(f"PASS score: {root() / 'SAMPLE_METRICS.csv'}")


# ---------------------------------------------------------------- full-mask prediction pass
def predict_month(month):
    out = root() / "pred" / f"month_{month:02d}"
    if (out / "SUMS.npz").is_file():
        print(f"skip predict M{month:02d}: done")
        return
    out.mkdir(exist_ok=True)
    metas, cols = C.manifest()
    m = metas[month - 1]
    width = m["row_width"]
    zcols, regions, lin = load_linear()
    if zcols[1:-1] != cols[2:]:
        raise RuntimeError("linear coefficients and the table have different inputs")
    lat, lon = np.load(C.COLUMNS / "lat.npy"), np.load(C.COLUMNS / "lon.npy")
    w = np.load(C.COLUMNS / "coslat.npy").astype(np.float64)
    ridx = np.searchsorted(regions, C.cell_country(lat, lon)[0])
    ncell = lat.size
    ti, bi, ri = cols.index("truth"), cols.index("MBC_forecast_mmweek"), cols.index("X_mean_mmweek")
    in_ix = [cols.index(c) for c in cols[2:]]
    cases = [(r["date"], int(r["year"])) for r in m["case_ranges"]]
    cy = np.array([y for _, y in cases])
    # per-cell LOYO climatology and 2.1 mos_raw from the extracted columns
    arr, _, ccases = C.load_month_columns(month)
    pos = {k: i for i, k in enumerate(ccases)}
    order = np.array([pos[k] for k in cases])
    O = np.asarray(arr["truth"], np.float64)[order]
    F = np.asarray(arr["raw"], np.float64)[order]
    clim_y, mos_y = {}, {}
    for y in set(cy.tolist()):
        tr = cy != y
        mo, mf = O[tr].mean(0), F[tr].mean(0)
        clim_y[y] = mo
        mos_y[y] = (mo, mf, ((F[tr] - mf) * (O[tr] - mo)).mean(0) / np.maximum(((F[tr] - mf) ** 2).mean(0), 1e-6))
    del O, F
    studies = [st for st in STUDIES if complete(st, "pred_sample", ".npz")[0]]  # written after the model
    for st in STUDIES:
        if st not in studies and complete(st, "pred_sample", ".npz")[1]:
            print(f"NOT PREDICTED {st}: only {complete(st, 'pred_sample', '.npz')[1]}/17 fits", flush=True)
    names = ["climatology", "raw", "mbc", "mos_raw"] + sorted(lin) + studies
    print(f"predict M{month:02d}: {len(cases)} cases x {ncell:,} cells; models {names}", flush=True)
    from numpy.lib.format import open_memmap

    # forecasts kept for group 3 (the rest are cheap to recompute): about 0.2 GB per model and month
    keep = [n for n in names if n in ("mbc", "mos_raw", "ridge_119_country") or n in studies]
    pred = {n: open_memmap(out / f"{n}.npy", mode="w+", dtype=np.float32, shape=(len(cases), ncell)) for n in keep}
    S = {n: np.zeros((len(cases), len(SUMS))) for n in names}
    cell_sse = {n: np.zeros((len(C.YEARS), ncell)) for n in names}
    cell_se = {n: np.zeros((len(C.YEARS), ncell)) for n in names}
    mm = np.memmap(C.FEATURES / f"month_{month:02d}.f32", dtype="<f4", mode="r").reshape(-1, width)
    models, model_year = {}, None
    for i in np.argsort(cy, kind="stable"):  # year order: each year's models are loaded once
        r = m["case_ranges"][i]
        y = int(r["year"])
        if y != model_year:  # load that year's LOYO models (reloaded only when the year changes)
            models = {}
            for st in studies:
                with open(root() / "models" / f"{st}_{y}.pkl", "rb") as fh:
                    models[st] = pickle.load(fh)
            model_year = y
        block = np.asarray(mm[r["offset"] : r["offset"] + r["count"]])
        if block.shape[0] != ncell:
            raise RuntimeError(f"month {month}: case {r['date']} {y} has {block.shape[0]} cells")
        o, mbc = block[:, ti].astype(np.float64), block[:, bi].astype(np.float64)
        Zin = block[:, in_ix].astype(np.float64)
        mo, mf, b = mos_y[y]
        f = {"climatology": clim_y[y], "raw": block[:, ri].astype(np.float64), "mbc": mbc,
             "mos_raw": np.maximum(mo + b * (block[:, ri] - mf), 0)}  # fmt: skip
        for n in lin:
            f[n] = linear_forecast(lin, n, y, month, ridx, Zin)
        for st in studies:
            mdl = models[st]
            X = np.ascontiguousarray(block[:, arm_cols(cols, mdl["arm"])])
            f[st] = np.maximum(mbc + predict_with(mdl["learner"], mdl["model"], X), 0)
        yi = C.YEARS.index(y)
        for n in names:
            if n in pred:
                pred[n][i] = f[n]
            S[n][i] = sums_vec(f[n], o, w, clim_y[y])
            e = f[n] - o
            cell_sse[n][yi] += e * e
            cell_se[n][yi] += e
        if (i + 1) % 25 == 0:
            print(f"predict M{month:02d}: {i + 1}/{len(cases)} cases", flush=True)
    for arr_ in pred.values():
        arr_.flush()
    np.savez_compressed(out / "CELLS.npz", **{f"sse|{n}": v.astype(np.float32) for n, v in cell_sse.items()},
                        **{f"se|{n}": v.astype(np.float32) for n, v in cell_se.items()},
                        n_cases=np.bincount([C.YEARS.index(y) for y in cy], minlength=len(C.YEARS)))  # fmt: skip
    np.savez(out / "SUMS.npz", names=np.array(names), year=cy, month=np.full(len(cy), month),
             **{f"S|{n}": v for n, v in S.items()})  # fmt: skip
    print(f"PASS predict M{month:02d}: {len(names)} models", flush=True)


def report_full():
    files = [root() / "pred" / f"month_{m:02d}" / "SUMS.npz" for m in range(1, 13)]
    missing = [f.parent.name for f in files if not f.is_file()]
    if missing:
        raise RuntimeError(f"prediction pass missing for {missing}")
    raw, years, months, common = {}, [], [], None
    for p in files:
        with np.load(p) as z:
            names = [str(n) for n in z["names"]]
            common = names if common is None else [n for n in common if n in names]
            years.append(z["year"])
            months.append(z["month"])
            for n in names:
                raw.setdefault(n, []).append(z[f"S|{n}"])
    per_model = {n: np.vstack(raw[n]) for n in common}
    uy, um = np.concatenate(years), np.concatenate(months)
    rm = from_sums(per_model["mbc"].sum(0))["rmse"]
    print(f"check: MBC RMSE 2005-2021 on the full mask = {rm:.3f} (gram check: 13.869)")
    write_table(root() / "FULL_METRICS.csv", "Group 2b on the full ICPAC mask (205,600 cells), leave one year out",
                per_model, periods(uy, um))  # fmt: skip
    res = bootstrap(per_model, uy, "Paired comparisons, full mask")
    (root() / "FULL_BOOTSTRAP.json").write_text(json.dumps(res, indent=1))
    sse, se, cnt = {}, {}, 0
    for mth in range(1, 13):  # per-cell RMSE and bias maps, 2006-2021
        with np.load(root() / "pred" / f"month_{mth:02d}" / "CELLS.npz") as z:
            cnt += int(z["n_cases"][1:].sum())
            for n in per_model:
                sse[n] = sse.get(n, 0) + z[f"sse|{n}"][1:].sum(0, dtype=np.float64)
                se[n] = se.get(n, 0) + z[f"se|{n}"][1:].sum(0, dtype=np.float64)
    np.savez_compressed(root() / "FULL_CELL_MAPS.npz", **{f"rmse|{n}": np.sqrt(sse[n] / cnt).astype(np.float32) for n in per_model},
                        **{f"bias|{n}": (se[n] / cnt).astype(np.float32) for n in per_model})  # fmt: skip
    print_sources()
    print("note: tuning saw every year 2005-2021; 2022-2024 is the clean test.")
    print(f"PASS report_full: {root() / 'FULL_METRICS.csv'}, FULL_CELL_MAPS.npz")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "bench", "tune", "fit", "score", "predict", "report_full"])
    ap.add_argument("--study", choices=STUDIES)
    ap.add_argument("--year", type=int)
    ap.add_argument("--month", type=int)
    ap.add_argument("--trials", type=int, default=int(os.environ.get("G2B_TRIALS", "40")))
    ap.add_argument("--timeout", type=int, default=int(os.environ.get("G2B_TUNE_SECONDS", str(8 * 3600))))
    a = ap.parse_args()
    if a.mode == "prepare":
        prepare()
    elif a.mode == "bench":
        bench()
    elif a.mode == "tune":
        tune(a.study, a.trials, a.timeout)
    elif a.mode == "fit":
        fit_year(a.study, a.year)
    elif a.mode == "score":
        score()
    elif a.mode == "predict":
        predict_month(a.month)
    else:
        report_full()
    return 0


if __name__ == "__main__":
    sys.exit(main())
