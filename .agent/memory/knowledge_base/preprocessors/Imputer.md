---
name: Imputer
description: Imputer fills missing values using a specified strategy, such as interpolation, forward filling, or replacement with a constant.
---

# Imputer

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `method` | `"drift"` | Use a linear trend (`"drift"`), interpolation (`"linear"`, `"nearest"`), directional filling (`"ffill"`/`"pad"`, `"bfill"`/`"backfill"`), a training statistic (`"mean"`, `"median"`), a fixed value (`"constant"`), random draws (`"random"`), or a model (`"forecaster"`). |
| `random_state` | `null` | Random seed for `"random"` imputation. The task seed overrides this value. |
| `value` | `null` | Fill value required when `method="constant"`. |
| `forecaster` | `null` | Forecasting model required when `method="forecaster"`. This method requires a Python object and cannot be configured through JSON. |
| `missing_values` | `null` | Additional value or list of values to treat as missing. Use `[0]` to mark zeros. By default, only existing missing values are filled. |
| `add_missing_mask` | `false` | Pass a Boolean `missing_mask` to the detector alongside the filled series. Each `true` entry marks a position that was missing before imputation. |
