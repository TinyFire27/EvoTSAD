---
name: USAD
family: deep_learning
paradigm: reconstruction
modeling_granularity: sliding_window
scoring_basis: reconstruction_error
scoring_scope: window
description: USAD adversarially trains two autoencoders with a shared encoder to learn normal temporal patterns, enabling the second autoencoder to distinguish the original input from the first autoencoder’s reconstruction. It measures anomaly severity by combining the deviations of both the direct and cascaded reconstructions from the observed values.
---

# USAD

## Mechanism

Two autoencoders share an encoder and have separate decoders. Both learn to reconstruct the input window directly. A third path feeds the first autoencoder’s reconstruction through the second autoencoder, producing a cascaded reconstruction.

Training alternates between two objectives. The first autoencoder learns to reduce the cascaded reconstruction error, while the second learns to increase it. Both objectives retain a direct reconstruction term. As training progresses, the cascaded term gains weight, strengthening the adversarial interaction.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Compare the direct reconstruction $A_t$ and the cascaded reconstruction $B_t$ with the original window. Assign the weighted mean of their whole-window squared errors to $t$.

$$
s_t = \frac{0.1}{L}\|W_t-A_t\|_2^2 + \frac{0.9}{L}\|W_t-B_t\|_2^2
$$

The first $L-1$ scores are zero.

## Preprocessing

`MinMaxScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `batch_size` | `128` | Number of windows per batch. |
| `win_len` | `5` | Sliding window length in points. |
| `hidden_dim` | `32` | Hidden layer width of the shared encoder and both decoders. |
| `latent_dim` | `8` | Width of the shared code passed to each decoder. |
| `epochs` | `10` | Maximum number of training epochs. |
| `lr` | `0.001` | Initial learning rate for both Adam optimizers. |
| `weight_decay` | `1e-05` | Weight decay coefficient for the optimizer. |
| `early_stop_patience` | `0` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `2026` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Audibert et al. (2020), USAD — UnSupervised Anomaly Detection on Multivariate Time Series](https://www.kdd.org/kdd2020/accepted-papers/view/usad-unsupervised-anomaly-detection-on-multivariate-time-series.html)
