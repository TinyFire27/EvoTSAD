---
name: ModernTCN
family: deep_learning
paradigm: reconstruction
modeling_granularity: sliding_window
scoring_basis: reconstruction_error
scoring_scope: window
description: ModernTCN divides the input window into patches, uses large-kernel depthwise convolutions to capture long-range temporal dependencies between patches, and applies pointwise convolutions to combine features for reconstruction. It measures anomaly severity by comparing reconstructed values with observed values.
---

# ModernTCN

## Mechanism

ModernTCN divides the input window into patches and maps each patch to a feature vector. A depthwise convolution with a large kernel processes each feature across many consecutive patches. Pointwise convolutions then combine features at each patch position.

A linear layer maps each feature vector back to a sequence of reconstructed values. The model concatenates these sequences in order and trims the result to the input window length, even when the input patches overlap. Training minimizes reconstruction error across the entire input window.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Assign to $t$ the mean squared reconstruction error over all $L$ points. Here $\hat W_{t,i}$ reconstructs the $i$-th value $W_{t,i}$ of this same window.

$$
s_t = \frac{1}{L}\sum_{i=1}^{L}\left(W_{t,i}-\hat W_{t,i}\right)^2
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `32` | Sliding window length in points. |
| `batch_size` | `128` | Number of windows per batch. |
| `patch_size` | `4` | Number of points in each temporal patch. |
| `patch_stride` | `2` | Step in points between consecutive patches. |
| `num_blocks` | `1` | Number of stacked temporal convolution blocks. |
| `d_model` | `8` | Number of feature channels per patch. |
| `large_size` | `13` | Temporal kernel width in patch positions. Patch stride sets the spacing between positions. |
| `small_size` | `5` | Kernel width of the parallel short-range convolution in patch positions. |
| `dropout` | `0.1` | Dropout probability during training. |
| `epochs` | `10` | Maximum number of training epochs. |
| `lr` | `0.0005` | Base learning rate for the epoch-wise decay schedule. |
| `early_stop_patience` | `3` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Luo and Wang (2024), ModernTCN — A Modern Pure Convolution Structure for General Time Series Analysis](https://proceedings.iclr.cc/paper_files/paper/2024/hash/86b1437c1e4c3b3c4debff98234a67e7-Abstract-Conference.html)
