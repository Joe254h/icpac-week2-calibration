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

| # | Method | Inputs | Status |
|---|---|---|---|
| 2.13 | Random forest | 119 | to do |
| 2.14 | Gradient boosting: CatBoost, LightGBM, XGBoost | 24 vs 119 | CatBoost written (6 folds × 2 arms) |
| 2.15 | Support vector regression | 119 (subsample) | to do |
| 2.16 | Neural network (MLP) | 119 | to do |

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
