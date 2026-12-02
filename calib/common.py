"""Shared pieces of the guided calibration study: paths, folds, data access and scoring.

Every group uses the same feature table (built by Joe254h/ICPAC_ML_AI_PRODUCT,
training/predictors/drivers_v1/feature_table.py), the same six year-block folds and the same
per-case weighted sums, so every method can be ranked in one table.

Environment:
  S2S_ROOT      default /scratch/njoel/s2s_master_data
  CALIB_TABLE   features_full (all 205,600 cells; default) or features (1 in 4)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

for _k in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_k, os.environ.get("SLURM_CPUS_PER_TASK", "1"))
import numpy as np

S2S = Path(os.environ.get("S2S_ROOT", "/scratch/njoel/s2s_master_data"))
EXP = S2S / "experiments/ICPAC_WEEK2_DRIVERS_245_V1"
TABLE = os.environ.get("CALIB_TABLE", "features_full")
TAG = "full" if TABLE.endswith("_full") else "quarter"
FEATURES = EXP / TABLE
WORK = EXP / "calibration"
COLUMNS = WORK / f"columns_{TAG}"
YEARS = tuple(range(2005, 2022))
FOLDS = [(2005, 2006, 2007), (2008, 2009, 2010), (2011, 2012, 2013), (2014, 2015, 2016),
         (2017, 2018, 2019), (2020, 2021)]  # fmt: skip
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}  # fmt: skip
SUM_KEYS = ("w", "sse", "sae", "se", "sf", "so", "sff", "soo", "sfo")
BASE_COLUMNS = {"truth": "truth", "coslat": "coslat", "raw": "X_mean_mmweek", "mbc": "MBC_forecast_mmweek",
                "lat": "latitude_deg", "lon": "longitude_deg"}  # fmt: skip


def out_dir(group: str) -> Path:
    d = WORK / f"{group}_{TAG}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def manifest():
    metas = [
        json.loads((FEATURES / f"month_{m:02d}.json").read_text()) for m in range(1, 13)
    ]
    cols = metas[0]["columns"]
    if any(m["columns"] != cols for m in metas):
        raise RuntimeError("feature table months have different columns")
    return metas, cols


def load_month_columns(month: int):
    """The extracted (cases x cells) arrays of one month: truth, raw, mbc; plus weights and cases."""
    d = COLUMNS / f"month_{month:02d}"
    meta = json.loads((d / "cases.json").read_text())
    arr = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("truth", "raw", "mbc")}
    w = np.load(COLUMNS / "coslat.npy")
    return arr, w, [(c["date"], int(c["year"])) for c in meta["cases"]]


def hindcast_month(date: str) -> int:
    return int(date[5:7])


def case_sums(f: np.ndarray, o: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted sums per case (cases x 9); f, o are (cases x cells), w is (cells,)."""
    f = np.asarray(f, np.float64)
    o = np.asarray(o, np.float64)
    e = f - o
    return np.stack([np.broadcast_to(w, f.shape).sum(1), (w * e * e).sum(1), (w * np.abs(e)).sum(1),
                     (w * e).sum(1), (w * f).sum(1), (w * o).sum(1), (w * f * f).sum(1),
                     (w * o * o).sum(1), (w * f * o).sum(1)], axis=1)  # fmt: skip


def stats(s) -> dict:
    w, sse, sae, se, sf, so, sff, soo, sfo = s
    mf, mo = sf / w, so / w
    cov = sfo / w - mf * mo
    r = cov / np.sqrt(max(sff / w - mf * mf, 1e-12) * max(soo / w - mo * mo, 1e-12))
    return {
        "rmse": float(np.sqrt(sse / w)),
        "mae": float(sae / w),
        "bias": float(se / w),
        "r": float(r),
    }


MASK = Path(
    os.environ.get(
        "CALIB_MASK",
        "/scratch/njoel/ICPAC_DATA_HUB/DOMAIN/authoritative_icpac11_mask.npz",
    )
)


def cell_country(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Country id (0 = none) of each cell from the ICPAC-11 mask, and the country names."""
    with np.load(MASK, allow_pickle=True) as z:
        la, lo, cid = z["latitude"], z["longitude"], z["country_id"]
        names = (
            [str(x) for x in z["country_names"]] if "country_names" in z.files else []
        )
    r = np.clip(np.rint((lat - la[0]) / (la[1] - la[0])).astype(int), 0, la.size - 1)
    c = np.clip(np.rint((lon - lo[0]) / (lo[1] - lo[0])).astype(int), 0, lo.size - 1)
    return cid[r, c].astype(np.int16), names


def folds(scheme: str = "block") -> list[tuple[int, ...]]:
    """'block': the six year blocks; 'loyo': leave one year out (17 folds)."""
    if scheme == "loyo":
        return [(y,) for y in YEARS]
    if scheme == "block":
        return list(FOLDS)
    raise ValueError(scheme)
