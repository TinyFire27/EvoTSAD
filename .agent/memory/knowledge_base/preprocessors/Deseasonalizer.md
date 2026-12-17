---
name: Deseasonalizer
description: Deseasonalizer estimates a repeating seasonal pattern from the training series and removes it by subtraction or division.
---

# Deseasonalizer

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `sp` | `1` | Number of time points per seasonal cycle. Fitting requires at least two complete cycles. Set `sp` above 1 to remove a repeating pattern. |
| `model` | `"additive"` | `"additive"` subtracts the estimated seasonal component. `"multiplicative"` divides by it and requires strictly positive training values. |
