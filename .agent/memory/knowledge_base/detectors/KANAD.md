---
name: KANAD
family: deep_learning
paradigm: forecasting
modeling_granularity: sliding_window
scoring_basis: prediction_error
scoring_scope: point
description: KANAD applies cosine basis functions to time positions and observed values in the input window to generate nonlinear features, then uses a convolutional network to learn local temporal patterns and predict the next value. It measures anomaly severity by comparing predicted values with observed values.
---

# KANAD

## Mechanism

KANAD constructs two sets of cosine features at several frequencies. One set encodes positions in the input window. The other applies cosine functions to the observed values at those positions. The network retains the observed values alongside both sets of features.

Short convolution kernels combine features at neighboring positions. A final convolution spans the entire input window to produce one predicted value. With the recommended preprocessing, the prediction target is the standardized first difference at the next time point.

### Anomaly Score Calculation

For point $t$, predict $x_t$ from the preceding $L$ points (`win_len`). The score is the absolute prediction error at $t$. With the preprocessing below, $x_t$ denotes the standardized first difference.

$$
s_t = \left|x_t-f(x_{t-L},\ldots,x_{t-1})\right|
$$

The first $L$ scores are zero.

## Preprocessing

`Differencer(lag=1, order=1)` → `StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `96` | Number of preceding points used for one prediction. |
| `order` | `2` | Number of cosine harmonics in the model. Independent of the differencing order. |
| `batch_size` | `1024` | Number of windows per batch. |
| `epochs` | `100` | Maximum number of training epochs. |
| `lr` | `0.01` | Initial Adam learning rate. |
| `early_stop_patience` | `3` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Zhou et al. (2025), KAN-AD — Time Series Anomaly Detection with Kolmogorov–Arnold Networks](https://proceedings.mlr.press/v267/zhou25u.html)
