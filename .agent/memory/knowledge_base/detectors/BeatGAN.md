---
name: BeatGAN
family: deep_learning
paradigm: reconstruction
modeling_granularity: sliding_window
scoring_basis: reconstruction_error
scoring_scope: window
description: BeatGAN uses a convolutional autoencoder as its generator and learns normal temporal patterns through adversarial training so that the reconstruction matches the input window in both observed values and temporal features extracted by the discriminator. It measures anomaly severity by combining differences between reconstructed and observed values with differences between discriminator features before and after reconstruction.
---

# BeatGAN

## Mechanism

A convolutional autoencoder generates a reconstruction of the entire input window. A discriminator processes both the input window and its reconstruction, averaging its feature maps over time before classifying each sequence as real or generated.

Training alternates between the two networks. The discriminator learns to distinguish the sequences. The generator learns to reproduce the observed values, match the discriminator’s pooled features, and make the reconstruction appear real to the discriminator.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Combine the last point’s squared reconstruction error with the mean squared difference between discriminator features of the original and reconstructed windows. Let $\hat W_t$ be the reconstructed window, $F$ the discriminator’s $d$-dimensional feature map and $\alpha$ be `score_recon_weight`.

$$
s_t = \alpha\left(x_t-\hat W_{t,L}\right)^2 + \frac{1-\alpha}{d}\|F(W_t)-F(\hat W_t)\|_2^2
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `64` | Sliding window length in points. |
| `latent_dim` | `16` | Number of channels in the encoded window. |
| `batch_size` | `128` | Number of windows per batch. |
| `hidden_dim` | `32` | Channel width of the generator and discriminator hidden layers. |
| `lr` | `0.0001` | Learning rate for both the generator and discriminator. |
| `epochs` | `30` | Maximum number of training epochs. |
| `recon_weight` | `10.0` | Weight of reconstruction loss during training. |
| `score_recon_weight` | `0.9` | Weight of the last point’s error during scoring. The remaining weight goes to the discriminator feature error. |
| `early_stop_patience` | `7` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Zhou et al. (2019), BeatGAN — Anomalous Rhythm Detection using Adversarially Generated Time Series](https://www.ijcai.org/proceedings/2019/616)
