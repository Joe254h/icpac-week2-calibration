# Group 2: statistical post-processing, machine learning and deep learning

**Goal:** predict what group 1 leaves wrong, using more information. This is where the 119 inputs
are tested.

**Target:** observed rain − stage-1 forecast (the residual), except 2.1 which predicts rain directly.
**Fitted:** on all cells together (pooled), on the training years of each fold, unless noted.

## 2a. Statistical (methods 2.1–2.12)

| # | Method | Inputs | What it does | Status |
|---|---|---|---|---|
| 2.1 | Linear regression (MOS) | ECMWF only, per cell | a + b·F, shrinks toward climatology when skill is low | done (1-in-4): 13.779 |
| 2.2 | Multiple regression | 119 | least squares on all inputs | to do |
| 2.3 | Ridge | 119 (and 24) | regression with small weights | done (1-in-4): 13.754 (119) vs 13.829 (24) |
| 2.4 | Lasso | 119 | sets useless inputs to zero: shows which drivers matter | to do |
| 2.5 | Elastic net | 119 | mix of ridge and lasso | to do |
| 2.6 | PCR | 119 | regression on the leading components | to do |
| 2.7 | Quantile regression | 119 | predicts the 10th, 50th, 90th percentiles | to do |
| 2.8 | GAM (splines) | 119 | smooth nonlinear curve per input | to do |
| 2.9 | CCA (CPT) | ECMWF maps (+ EOF drivers) | maps forecast patterns to observed patterns | to do |
| 2.10 | SVD / MCA | ECMWF maps (+ EOF drivers) | like CCA, on covariance | to do |
| 2.11 | Analogs | 119 | uses the outcome of the most similar past situations | to do |
| 2.12 | Persistence post-processing | ECMWF + antecedent rain | adds recent observed rain to the regression | to do |

## 2b. Machine learning (methods 2.13–2.16), on the stage-1 residual

| # | Method | Inputs | Study | Status |
|---|---|---|---|---|
| 2.13 | Random forest | 119 | rf_B | written |
| 2.14 | Gradient boosting: CatBoost, LightGBM, XGBoost | 24 (arm A) vs 119 (arm B) | catboost_A/B, lightgbm_A/B, xgboost_A/B | written |
| 2.15 | Support vector regression (approximate: Nystroem RBF features + linear SVR) | 119, 400k-row subsample | svr_B | written |
| 2.16 | Neural network (MLP, sklearn) | 119 | mlp_B | written |

**Design** (`calib/group2b.py`):

- **Target:** truth − MBC; forecast = max(MBC + prediction, 0).
- **Training rows:** the group 2a row sample (every 64th mask cell, all 3,148 cases, about 10 million rows), cached once as one memory-mapped file.
- **Leave one year out (17 folds):** each year is predicted by a model trained on the other 16 years. Cases starting within 14 days of the held-out year are left out (week-2 windows cross New Year).
- **Learning curves:** the held-out year is only *recorded* as a learning curve (train and held-out RMSE per tree or epoch). It never stops training or picks a model. Curves are in `curves/<study>_<year>.json`.
- **Reused from the old repo** (`drivers_v1/cv_catboost.py`): the operational CatBoost settings (300 trees, depth 6, learning rate 0.05, L2 8, 254 borders, RMSE, plain boosting, no bootstrap). They are the CatBoost default and trial 0 of both CatBoost studies, so tuning can only beat them. The column check for arm A (the 24 inputs end at `atmospheric_PC17`, MBC is input 7) also comes from there; every other study starts from its default as trial 0.
- **Tuning:** one Optuna study per learner × arm, with the same trial cap and time limit for each study. The objective is RMSE over three year-block inner folds (2005–10, 2011–16, 2017–21) on a 2-million-row subsample. Tuning sees 2005–2021, so 2022–2024 is the clean test.
- **Benchmarks on the same rows, also leave one year out:** climatology, raw, MBC, 2.1 mos_raw and every 2a linear model.
- **Metrics:** RMSE, MAE, bias, r, anomaly correlation, MSE skill vs climatology and vs MBC, KGE, and POD / FAR / ETS / frequency bias at 1, 10, 25 and 50 mm/week. They are reported by season and by year, with a year-block bootstrap for 119 vs 24 and for ML vs the best linear model.
- **Outputs:** first on the sample's held-out rows (`SAMPLE_METRICS.csv`), then on all 205,600 cells (`FULL_METRICS.csv`, `FULL_CELL_MAPS.npz`, and per-month forecasts in `pred/` for group 3).

**How to run** (one command, `parallel` partition, 48 CPUs per job, 4 jobs per node):

```bash
cd ~/icpac-week2-calibration && git pull
bash group2_postprocessing/submit_group2b.sh
```

| Step | Jobs | Estimated wall time |
|---|---|---|
| linear models refitted leave one year out | 1 | 10–30 min |
| prepare (cache + benchmarks) | 1 | 15–30 min |
| bench (timings → `BENCH.json`, real per-learner estimates) | 1 | 15–30 min, alongside tuning |
| Optuna tuning, 9 studies × 4 workers, all at once | 36 | up to 8 h (time limit) |
| leave-one-year-out fits, 9 × 17, up to 40 running | 153 | about 3–6 h |
| score on the sample | 1 | 10 min |
| prediction pass, one job per month | 12 | 1–2 h (disk bound) |
| full-mask report | 1 | 10 min |

Total: about 12–16 h. The script reads the partition's time limit and never asks for more. A
study whose tuning produced no finished trial is not fitted with defaults unless you set
`G2B_ALLOW_DEFAULT=1`. Before any long job starts, `prepare` checks that Optuna's journal storage
and all six learners work. The bench log replaces these estimates with measured ones. Every step skips
finished work, so rerunning the script after a failure redoes only what is missing. Disk: about
30 GB of forecasts in `pred/`.

## 2c. Deep learning (methods 2.17–2.19)

These work on whole maps, not table rows: the inputs become map layers (ECMWF fields + the gridded
drivers), which needs a new gridded data format and a GPU.

| # | Method | Status |
|---|---|---|
| 2.17 | CNN / U-Net | to do |
| 2.18 | ConvLSTM / transformers | to do |
| 2.19 | GAN / diffusion | to do |

**Decisions:** after 2a, do the 119 inputs help a statistical model? After 2b, does ML beat the
best statistical method, and by how much? After 2c, is deep learning worth its cost?
