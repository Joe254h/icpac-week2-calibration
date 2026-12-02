# Group 1: bias correction (ECMWF only)

**Goal:** find the best way to correct the ECMWF forecast itself. The winner becomes **stage 1**
of the hybrid (today that is MBC).

**Inputs:** ECMWF week-2 rainfall (ensemble mean) for each cell; CHIRPS observations to fit.
None of these methods uses the 119 inputs.

**Fitted:** separately for every 0.05° cell and calendar month, on the training years of each fold.

| # | Method | What it does | Formula (F forecast, O observed, bars = training means) | Status |
|---|---|---|---|---|
| 1.1 | Additive (delta) | removes the mean error | F + (Ō − F̄) | done (1-in-4) |
| 1.2 | Linear scaling | rescales the amount | F × Ō / F̄ | done (1-in-4) |
| 1.3 | MBC (operational) | linear scaling with a prior toward 1, factor 0.2–3 | F × clip((ΣO + λ)/(ΣF + λ)) | done (1-in-4) |
| 1.4 | LOCI | matches wet-day frequency, then scales wet-day intensity | threshold + scaling of wet days | to do |
| 1.5 | Variance scaling | matches mean and spread (on √rain) | (√Ō + r(√F − √F̄))², r = σO/σF ≤ 3 | fixed, rerun pending |
| 1.6 | Power transformation | treats light and heavy rain differently | a·Fᵇ, fitted to mean and CV | to do |
| 1.7 | Empirical QM | matches the whole distribution | F_O⁻¹(F_F(F)) | done (1-in-4) |
| 1.8 | Parametric QM | QM with fitted gamma / Weibull | Γ_O⁻¹(Γ_F(F)) | to do |
| 1.9 | QDM | QM that keeps the forecast's relative change | F × F_O⁻¹(τ)/F_F⁻¹(τ) | to do |
| 1.10 | Wet-day frequency adjustment | sets the dry/wet threshold to the observed wet-day share | F below threshold → 0 | to do |
| 1.11 | Adaptive (decaying average) | updates the bias from recent errors | b ← (1−w)b + w(F − O) | written |
| 1.12 | Kalman filter | adaptive, with the update weight learned | Kalman gain on the bias | to do |
| 1.13 | Rolling window | factors from the last N years only | linear scaling on a moving window | to do |

**Results so far** (1-in-4 cells, out of fold, RMSE mm/week): MBC 13.872, linear scaling 13.935,
additive 14.170, empirical QM 16.306, raw ECMWF 15.585, climatology 15.652.

**Decision at the end of group 1:** the stage-1 method for group 2 (MBC unless another method is
clearly better and stable across seasons and years).
