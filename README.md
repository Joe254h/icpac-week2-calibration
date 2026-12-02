# ICPAC week-2 rainfall calibration: a guided study

A step-by-step comparison of calibration methods for ECMWF week-2 (days 8–14) rainfall over the
ICPAC-11 region at 0.05°, from simple bias correction to machine learning and probabilistic
forecasts. Every method uses the same data, the same years and the same scores, so the results
can be ranked fairly.

## The idea in one picture

```
ECMWF week-2 forecast ──► Group 1  BIAS CORRECTION          fixes the forecast's own errors
                              │      (ECMWF only)
                              ▼
                          Group 2  POST-PROCESSING           predicts the remaining error
                              │      (ECMWF only, or all 119 inputs; includes ML and deep learning)
                              ▼
                          Group 3  PROBABILISTIC CALIBRATION turns the forecast into chances
                                     (ECMWF ensemble, or all 119 inputs)
                              ▼
                     0.05° rainfall amount + tercile probabilities for the bulletin
```

We go **one group at a time, in order**. Each group ends with a review and a decision before the
next one starts.

## Which methods use ECMWF only, and which use all 119 inputs

**ECMWF only** means the method sees only the ECMWF rainfall forecast (and observations to fit it).
**All 119** means the 24 operational inputs + 65 PCA components + 30 EOF values from the
245-predictor registry.

| Group | ECMWF only | All 119 inputs |
|---|---|---|
| **1 Bias correction** | **all 13 methods** | none (by definition) |
| **2 Post-processing** | 2.1 linear regression (MOS); 2.9 CCA and 2.10 SVD/MCA (ECMWF maps, EOF drivers optional) | 2.2–2.8 multiple, ridge, lasso, elastic net, PCR, quantile regression, GAM; 2.11 analogs; 2.12 persistence (antecedent rain from the 119); **2.13–2.16 machine learning**; **2.17–2.19 deep learning** (as map layers) |
| **3 Probabilistic** | 3.1 EMOS (base), 3.2 CSGD, 3.4 BMA, 3.5 rank-histogram, 3.6 ensemble dressing, 3.7 ECC / Schaake | 3.1 EMOS with predictors, 3.3 logistic terciles, **3.8 quantile gradient boosting, 3.9 distributional forests, 3.10 probabilistic neural networks** |

Why group 1 never uses the 119: bias correction is fitted separately in every cell from about
230 past weeks; fitting 119 numbers per cell from 230 weeks would overfit. Methods that use the 119
are fitted on all cells together (hundreds of millions of rows), which can support many inputs.

The full list, with status and data source for each method, is in
[`methods_registry.csv`](methods_registry.csv).

## The guided path

| Stage | What | Decision at the end |
|---|---|---|
| 0 | Data and rules (below) | — |
| **1** | [Group 1: bias correction](group1_bias_correction/README.md), 13 methods | which bias correction is the best **stage 1** (MBC or another) |
| **2a** | [Group 2: statistical post-processing](group2_postprocessing/README.md), methods 2.1–2.12 | do the 119 inputs help a linear/statistical model? |
| **2b** | Group 2: machine learning, methods 2.13–2.16, on the residual of the chosen stage 1 | does ML with the 119 inputs beat the statistical methods? |
| **2c** | Group 2: deep learning, methods 2.17–2.19 (needs gridded maps and a GPU) | worth the cost? |
| **3** | [Group 3: probabilistic calibration](group3_probabilistic/README.md), 10 methods | which method gives reliable tercile probabilities |
| 4 | Final model: refit on 2005–2021, one test on 2022–2024 | operational candidate |

## Rules every method follows (so the comparison is fair)

1. **Same data:** the step-2 table of the driver experiment (3,148 cases, 2005–2021; all 205,600
   mask cells with CHIRPS, or the 1-in-4 sample for quick runs).
2. **Same folds:** six blocks of consecutive years: 2005–07, 2008–10, 2011–13, 2014–16, 2017–19,
   2020–21. Each method is fitted on the other years and scored on the held-out block.
3. **Nothing from the scored years is used to fit**, except where a method is online by design
   (adaptive, Kalman): those use only errors already observed (16-day lag).
4. **Same scores:** RMSE, MAE, bias, correlation and skill against climatology, overall, by season,
   by year and by country; CRPS, Brier and reliability for group 3; year-block bootstrap intervals.
5. **2022–2024 is never used until stage 4.**
6. **Forecasts are clipped at 0 mm.**

## Where the data and earlier code live

- HPC experiment folder: `/scratch/njoel/s2s_master_data/experiments/ICPAC_WEEK2_DRIVERS_245_V1/`
  (`features/` 1-in-4 table, `features_full/` full mask, `groups/` and `pca/` reductions).
- The data pipeline (PCA, EOFs, feature table) and the first runs of several methods are in
  `Joe254h/ICPAC_ML_AI_PRODUCT`, `training/predictors/drivers_v1/`. This repository reuses their
  outputs and their fold and scoring conventions.
