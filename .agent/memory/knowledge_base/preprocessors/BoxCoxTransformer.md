---
name: BoxCoxTransformer
description: BoxCoxTransformer applies a Box-Cox power transformation to reduce skewness and stabilize variance.
---

# BoxCoxTransformer

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `bounds` | `null` | Optional finite `[lower, upper]` limits for estimating the power with `"mle"` or `"pearsonr"`. Leave `null` for `"guerrero"` in JSON. Ignored for `"fixed"`. |
| `method` | `"mle"` | Estimate the power by maximum likelihood (`"mle"`), normal probability plot correlation (`"pearsonr"`), or seasonal variance stabilization (`"guerrero"`). Use `"fixed"` to set it directly. Avoid `"all"` because it returns two powers for one series. |
| `sp` | `null` | Number of time points per seasonal cycle. Required for `"guerrero"` and must be an integer of at least 2. |
| `lambda_fixed` | `0.0` | Power used when `method="fixed"`. A value of 0 gives a logarithmic transform for positive inputs. |
| `enforce_positive` | `true` | Fit on absolute values and multiply each transformed value by the original sign. Zeros can still cause fitting errors or nonfinite outputs. |
