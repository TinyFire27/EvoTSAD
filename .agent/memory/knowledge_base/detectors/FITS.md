---
name: FITS
family: deep_learning
paradigm: reconstruction
modeling_granularity: sliding_window
scoring_basis: reconstruction_error
scoring_scope: window
description: FITS downsamples the input window, extracts low-frequency components with a Fourier transform, interpolates the spectrum using a learned complex-valued linear map, and applies an inverse Fourier transform to reconstruct the input window at its original temporal resolution. It measures anomaly severity by comparing reconstructed values with observed values.
---

# FITS

## Mechanism

FITS keeps evenly spaced observed values from the input window and normalizes them before applying a Fourier transform. A learned complex-valued linear layer expands the retained low-frequency coefficients, adjusting both amplitude and phase. The remaining frequency bins are set to zero.

An inverse Fourier transform returns the reconstruction to the original time grid. FITS then restores the scale and mean of the downsampled values. Training compares the reconstruction with the entire input window, including positions omitted during downsampling.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Assign to $t$ the mean squared reconstruction error over all $L$ points. Here $\hat W_{t,i}$ reconstructs the $i$-th value $W_{t,i}$ of this same window. This includes points skipped during downsampling.

$$
s_t = \frac{1}{L}\sum_{i=1}^{L}\left(W_{t,i}-\hat W_{t,i}\right)^2
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `batch_size` | `1024` | Number of windows per batch. |
| `win_len` | `64` | Number of original points to reconstruct. |
| `downsample_rate` | `2` | Stride between retained points. A stride of 2 keeps every other point. |
| `cut_freq` | `16` | Number of retained frequency bins, including zero frequency. The input and expanded spectra must fit their respective FFT lengths. |
| `epochs` | `10` | Maximum number of training epochs. |
| `lr` | `0.0001` | Adam learning rate. |
| `early_stop_patience` | `3` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Xu et al. (2024), FITS — Modeling Time Series with 10k Parameters](https://arxiv.org/abs/2307.03756)
