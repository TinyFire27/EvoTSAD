---
name: TimesNet
family: deep_learning
paradigm: reconstruction
modeling_granularity: sliding_window
scoring_basis: reconstruction_error
scoring_scope: point
description: TimesNet uses a Fourier transform to identify dominant periods, reshapes the input window into a two-dimensional grid for each period, and applies two-dimensional convolutions to model variation within and across cycles before combining features from multiple periods for reconstruction. It measures anomaly severity by comparing reconstructed values with observed values.
---

# TimesNet

## Mechanism

Each TimesBlock selects dominant periods from the Fourier amplitudes of its input features, averaged across the batch and feature channels. Input windows in the same batch therefore share the selected periods. For each period, the block arranges successive cycles in rows, aligning the same phase across rows.

Two-dimensional convolutions capture variation both within a cycle and across cycles. The block restores chronological order and combines the outputs using the Fourier amplitudes of each individual input window. Training minimizes reconstruction error across the entire input window.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Reconstruct the window and score only its last point. The score is the squared difference between $x_t$ and the last reconstructed value $\hat W_{t,L}$.

$$
s_t = \left(x_t-\hat W_{t,L}\right)^2
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `batch_size` | `128` | Windows per batch. Frequency selection uses the batch-average spectrum during scoring. |
| `win_len` | `100` | Sliding window length in points. Sets the span of the frequency analysis. |
| `d_model` | `64` | Width of the temporal embedding and hidden representations. |
| `d_ff` | `64` | Hidden channel width between the two convolution stages of a TimesBlock. |
| `e_layers` | `2` | Number of stacked TimesBlocks. |
| `top_k` | `5` | Number of dominant frequency bins used to form period-specific grids. |
| `num_kernels` | `6` | Number of parallel kernel sizes per convolution stage. |
| `dropout_rate` | `0.1` | Dropout probability during training. |
| `lr` | `0.0001` | Adam learning rate. |
| `epochs` | `10` | Maximum number of training epochs. |
| `early_stop_patience` | `3` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Wu et al. (2023), TimesNet — Temporal 2D-Variation Modeling for General Time Series Analysis](https://arxiv.org/abs/2210.02186)
