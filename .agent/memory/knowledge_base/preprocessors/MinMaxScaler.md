---
name: MinMaxScaler
description: MinMaxScaler maps the minimum and maximum of the training series to the endpoints of a specified range and rescales observed values linearly.
---

# MinMaxScaler

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `feature_range` | `[0.0, 1.0]` | Target range `[lower, upper]` for the training series. The lower bound must be smaller than the upper bound. |
| `clip` | `false` | Clip transformed values to `feature_range`. When disabled, values outside the training range can exceed either bound. |
