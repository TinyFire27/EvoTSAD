---
name: DAGMM
family: deep_learning
paradigm: density
modeling_granularity: sliding_window
scoring_basis: negative_log_likelihood
scoring_scope: window
description: DAGMM uses an autoencoder to extract a low-dimensional representation of the input window, combines it with relative reconstruction error and cosine similarity to form a joint feature vector, and jointly trains a Gaussian mixture model with the autoencoder to learn the distribution of these vectors. It measures anomaly severity using the probability density of the input window in the joint feature space, with lower density indicating a more severe anomaly.
---

# DAGMM

## Mechanism

An estimation network receives the latent vector from an autoencoder together with the relative reconstruction error and cosine similarity for the input window. It assigns a membership probability to each Gaussian component. These probabilities determine the mixture weights, means, and covariances.

The networks train jointly to reduce reconstruction error and negative log-likelihood. A penalty discourages component variances from collapsing toward zero. After training, DAGMM recomputes the mixture parameters over all training windows and keeps them fixed during inference.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Form $z_t$ from the window embedding, relative reconstruction error and cosine similarity. Assign to $t$ the negative log-likelihood of this vector under the fitted Gaussian mixture with weights $\pi_j$, means $\mu_j$ and covariances $\Sigma_j$.

$$
s_t = -\log\!\left(\sum_j \pi_j\,\mathcal{N}(z_t\mid\mu_j,\Sigma_j)\right)
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `64` | Sliding window length in points. |
| `n_gmm` | `3` | Number of Gaussian mixture components. |
| `batch_size` | `128` | Number of windows per batch. |
| `latent_dim` | `4` | Width of the encoded window. The mixture receives `latent_dim + 2` features. |
| `ae_hidden` | `[64, 32]` | Hidden layer widths of the encoder, reversed in the decoder. |
| `est_hidden` | `[16]` | Hidden layer widths of the mixture membership network. |
| `lr` | `0.0001` | Adam learning rate. |
| `epochs` | `30` | Maximum number of training epochs. |
| `weight_decay` | `0.0` | Weight decay coefficient for the optimizer. |
| `early_stop_patience` | `0` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Zong et al. (2018), Deep Autoencoding Gaussian Mixture Model for Unsupervised Anomaly Detection](https://bzong.github.io/doc/iclr18-dagmm.pdf)
