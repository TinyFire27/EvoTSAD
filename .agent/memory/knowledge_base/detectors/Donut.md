---
name: Donut
family: deep_learning
paradigm: probabilistic_reconstruction
modeling_granularity: sliding_window
scoring_basis: negative_log_likelihood
scoring_scope: point
description: Donut uses a variational autoencoder to model the latent distribution of the input window, randomly masks some observed values so the model learns normal temporal patterns from the remaining values, and estimates the reconstruction distribution through Monte Carlo sampling. It measures anomaly severity using the likelihood of the observed value under the reconstruction distribution, with lower likelihood indicating a more severe anomaly.
---

# Donut

## Mechanism

During training, Donut randomly masks some observed values in each input window. The encoder infers a Gaussian distribution over a single latent vector for the entire input window. The decoder maps each draw from that distribution to a Gaussian mean and variance at every time point.

Only unmasked positions contribute to the reconstruction loss. Donut also scales the contribution of the latent prior by the fraction of unmasked positions, so the prior carries less weight when fewer observed values are available.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). For each of $M$ latent samples (`mc_samples`), let $\mu_m$ and $v_m$ be the decoded mean and variance at the last point. Average the Gaussian negative log-likelihood of the observed $x_t$ across samples, omitting the constant term.

$$
s_t = \frac{1}{2M}\sum_{m=1}^{M}\left(\log v_m+\frac{(x_t-\mu_m)^2}{v_m}\right)
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `120` | Sliding window length in points. |
| `h_dim` | `[100, 100]` | Hidden layer widths of the encoder and decoder. |
| `z_dim` | `5` | Number of coordinates in each latent code. |
| `mask_prob` | `0.01` | Probability of masking each input value during training. |
| `mc_samples` | `256` | Number of latent samples averaged per score. |
| `batch_size` | `128` | Number of windows per batch. |
| `epochs` | `50` | Maximum number of training epochs. |
| `lr` | `0.001` | Initial AdamW learning rate. |
| `weight_decay` | `0.001` | Weight decay coefficient for the optimizer. |
| `early_stop_patience` | `7` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Xu et al. (2018), Unsupervised Anomaly Detection via Variational Auto-Encoder for Seasonal KPIs in Web Applications](https://arxiv.org/abs/1802.03903)
