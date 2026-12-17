---
name: Detrender
description: Detrender fits a trend model to the training series and removes the estimated trend by subtraction or division.
---

# Detrender

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `forecaster` | `null` | Model used to estimate the trend. `null` fits a linear trend. Custom forecasters require a Python object and cannot be supplied through JSON. |
| `model` | `"additive"` | `"additive"` subtracts the estimated trend from each observed value. `"multiplicative"` divides by the trend and requires nonzero trend values. |
