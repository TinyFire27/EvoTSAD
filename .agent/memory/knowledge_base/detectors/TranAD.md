---
name: TranAD
family: deep_learning
paradigm: reconstruction
modeling_granularity: sliding_window
scoring_basis: reconstruction_error
scoring_scope: point
description: TranAD uses a Transformer to learn temporal dependencies within the input window and performs reconstruction in two passes, using the reconstruction errors from the first pass to guide the second. It measures anomaly severity by comparing the reconstructed value from the second pass with the observed value.
---

# TranAD

## Mechanism

TranAD uses a shared Transformer encoder and two decoders. Both decoders use the observed value at the last point of the input window as their query. The first pass pairs each observed value with a zero in an auxiliary channel and produces a single reconstructed value.

TranAD computes a focus score at each position by squaring the difference between its observed value and that single reconstruction. The encoder processes the input window again with these scores as the auxiliary channel. The second decoder reconstructs the same point. Training gradually shifts weight from the first reconstruction loss to the second.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). The first pass guides the second reconstruction. The score at $t$ uses only the squared error between $x_t$ and its second-pass reconstruction $\hat x_t^{(2)}$.

$$
s_t = \left(x_t-\hat x_t^{(2)}\right)^2
$$

The first $L-1$ scores are zero.

## Preprocessing

`MinMaxScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `batch_size` | `128` | Number of windows per batch. |
| `win_len` | `10` | Sliding window length in points, including the reconstruction target. |
| `d_ff` | `16` | Hidden width of the feed-forward layers in the encoder and both decoders. |
| `dropout_rate` | `0.1` | Dropout probability during training. |
| `lr` | `0.0001` | Initial AdamW learning rate for the encoder and both decoders. |
| `epochs` | `5` | Maximum number of training epochs. |
| `early_stop_patience` | `0` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Tuli et al. (2022), TranAD — Deep Transformer Networks for Anomaly Detection in Multivariate Time Series Data](https://www.vldb.org/pvldb/vol15/p1201-tuli.pdf)
