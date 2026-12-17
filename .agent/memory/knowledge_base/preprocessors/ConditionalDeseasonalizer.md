---
name: ConditionalDeseasonalizer
description: ConditionalDeseasonalizer tests the training series for seasonality and removes the estimated seasonal pattern only if the test detects seasonality.
---

# ConditionalDeseasonalizer

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `seasonality_test` | `null` | `null` uses an autocorrelation test at lag `sp`. A custom test requires a Python callable and cannot be supplied through JSON. |
| `sp` | `1` | Number of time points per seasonal cycle. The default test leaves the series unchanged if `sp=1` or the training series contains fewer than three complete cycles. |
| `model` | `"additive"` | `"additive"` subtracts the estimated seasonal component. `"multiplicative"` divides by it and requires strictly positive training values. |
