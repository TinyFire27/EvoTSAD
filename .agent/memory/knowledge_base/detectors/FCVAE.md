---
name: FCVAE
family: deep_learning
paradigm: probabilistic_reconstruction
modeling_granularity: sliding_window
scoring_basis: negative_log_likelihood
scoring_scope: point
description: FCVAE uses Fourier transforms to extract global and local frequency-domain features from the input window, aggregates local frequency information through attention, and conditions a variational autoencoder on both sets of features to learn the conditional reconstruction distribution of temporal patterns. It measures anomaly severity using the likelihood of the observed value under the reconstruction distribution, with lower likelihood indicating a more severe anomaly.
---

# FCVAE

## Mechanism

FCVAE excludes the last point of the input window from the global Fourier transform and masks its observed value before computing local spectra over short patches. Self-attention combines information across the patches. The resulting local features and the global spectrum jointly condition both the encoder and the decoder.

During inference, FCVAE keeps the frequency features fixed. It repeatedly updates the value at the last point of the input window using the decoder’s estimated mean while retaining the earlier observed values.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Iteratively replace the last point with its reconstructed mean while keeping earlier values fixed. For each of $M=128$ latent samples, let $\mu_m$ and $v_m$ be the decoded mean and variance at the last point. Average the Gaussian negative log-likelihood of the observed $x_t$ across samples, omitting the constant term.

$$
s_t = \frac{1}{2M}\sum_{m=1}^{M}\left(\log v_m+\frac{(x_t-\mu_m)^2}{v_m}\right)
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler` → `Imputer(method="constant", value=0, add_missing_mask=True)`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `batch_size` | `256` | Number of windows per batch. |
| `win_len` | `128` | Sliding window length in points. Sets the span of the global spectrum. |
| `latent_dim` | `8` | Number of coordinates in each latent code. |
| `condition_emb_dim` | `16` | Embedding width of each frequency condition, global and local. |
| `d_model` | `256` | Width of the local frequency features used by attention. |
| `d_inner` | `512` | Feed-forward hidden width and total width used to size attention heads. |
| `n_head` | `8` | Number of attention heads for local frequency features. |
| `kernel_size` | `16` | Number of points per local Fourier transform. |
| `stride` | `16` | Step in points between local Fourier transforms within a window. |
| `dropout_rate` | `0.05` | Dropout probability for the frequency condition during training. |
| `lr` | `0.0005` | Adam learning rate. |
| `epochs` | `30` | Maximum number of training epochs. |
| `missing_data_rate` | `0.0` | Rate of simulated missing values in training windows. |
| `point_ano_rate` | `0.0` | Fraction of the batch copied with a synthetic spike at the last point. |
| `seg_ano_rate` | `0.0` | Fraction of the batch copied with a suffix from a different window. |
| `early_stop_patience` | `5` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Wang et al. (2024), Revisiting VAE for Unsupervised Time Series Anomaly Detection — A Frequency Perspective](https://arxiv.org/abs/2402.02820)
