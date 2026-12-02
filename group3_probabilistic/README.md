# Group 3: probabilistic calibration

**Goal:** turn the forecast into reliable probabilities, for example the chance of below-normal,
normal and above-normal rain that ICPAC's tercile bulletins need.

**Scores:** CRPS, Brier score, ranked probability skill score (terciles), reliability diagrams, ROC.

| # | Method | Inputs | What it does | Status |
|---|---|---|---|---|
| 3.1 | EMOS / NGR | ECMWF mean + spread (optionally + 119) | Gaussian on transformed rain; mean and spread from the inputs | to do |
| 3.2 | CSGD | ECMWF mean + spread | censored-shifted gamma: the standard for rain with zeros | to do |
| 3.3 | Logistic regression | ECMWF only or 119 | probability of each tercile or event | to do |
| 3.4 | BMA | ECMWF 10 members | weighted mixture of member distributions | to do |
| 3.5 | Rank-histogram recalibration | ECMWF 10 members | fixes over- or under-confidence | to do |
| 3.6 | Ensemble dressing / kernels | ECMWF 10 members | smooths members into a distribution | to do |
| 3.7 | ECC / Schaake shuffle | ECMWF members + observed history | keeps realistic spatial patterns in calibrated ensembles | to do |
| 3.8 | Quantile gradient boosting | 119 | predicts quantiles with CatBoost / LightGBM | to do |
| 3.9 | Distributional regression forests | 119 | forest that predicts a full distribution | to do |
| 3.10 | Probabilistic neural networks | 119 or maps | network that outputs distribution parameters | to do |

Methods 3.4–3.7 need the 10 ECMWF members (the zarr archive), not only the table's mean and spread.

**Decision at the end:** the probabilistic method for the bulletin's tercile forecast.
