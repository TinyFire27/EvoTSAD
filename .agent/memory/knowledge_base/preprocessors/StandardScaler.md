---
name: StandardScaler
description: StandardScaler standardizes observed values using the mean and standard deviation of the training series.
---

# StandardScaler

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `with_mean` | `true` | Subtract the training mean from each observed value. |
| `with_std` | `true` | Divide by the training standard deviation. A constant training series uses a scale factor of 1. |
