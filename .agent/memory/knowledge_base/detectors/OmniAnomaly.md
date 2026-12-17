---
name: OmniAnomaly
family: deep_learning
paradigm: probabilistic_reconstruction
modeling_granularity: sliding_window
scoring_basis: negative_log_likelihood
scoring_scope: point
description: OmniAnomaly combines a recurrent neural network with variational inference to model temporal dependencies between latent states in the input window, uses normalizing flows to capture complex latent distributions, and estimates the reconstruction distribution of observed values with a recurrent decoder. It measures anomaly severity using the likelihood of the observed value under the reconstruction distribution, with lower likelihood indicating a more severe anomaly.
---

# OmniAnomaly

## Mechanism

A recurrent encoder summarizes the observed values up to each position in the input window. The model uses each summary and the preceding latent state to draw the next latent state. Planar normalizing flows transform these draws to represent more complex distributions.

During inference, the decoder receives the average of the sampled latent trajectories and estimates a Gaussian mean and variance at each time point.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Average the sampled latent trajectories before decoding. The score at $t$ is the Gaussian negative log-likelihood of the last point $x_t$ under its decoded mean $\mu_t$ and variance $v_t$.

$$
s_t = \frac{1}{2}\left(\log(2\pi v_t)+\frac{(x_t-\mu_t)^2}{v_t}\right)
$$

The first $L-1$ scores are zero.

## Preprocessing

`Imputer(method="constant", value=0)` → `MinMaxScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `64` | Sliding window length in points. |
| `batch_size` | `50` | Number of windows per batch. |
| `mc_samples` | `8` | Number of latent trajectories averaged before decoding. |
| `hidden_dim` | `128` | Recurrent state width in the encoder and decoder. |
| `dense_dim` | `128` | Width of the dense features produced by the recurrent networks. |
| `latent_dim` | `3` | Number of latent coordinates per time step. |
| `n_flows` | `4` | Number of planar transformations applied to each posterior sample. |
| `std_epsilon` | `0.0001` | Positive floor added to posterior and decoder standard deviations. |
| `lr` | `0.001` | Initial Adam learning rate. |
| `epochs` | `20` | Maximum number of training epochs. |
| `early_stop_patience` | `7` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Su et al. (2019), Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network](https://netman.aiops.org/~peidan/ANM2023/5.KPIAnomalyDetection/LectureCoverage/2019KDD_OmniAnomaly.pdf)
