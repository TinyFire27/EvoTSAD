---
name: AnomalyTransformer
family: deep_learning
paradigm: reconstruction
modeling_granularity: sliding_window
scoring_basis: reconstruction_error
scoring_scope: point
description: AnomalyTransformer uses self-attention to learn association distributions across time points in the input window, models local temporal associations with a Gaussian prior, and uses minimax training to accentuate differences in how normal and anomalous patterns relate across time. It measures anomaly severity by weighting the reconstruction error according to the discrepancy between the learned association distribution and the Gaussian prior.
---

# AnomalyTransformer

## Mechanism

For each point in the input window, self-attention learns a distribution over all positions. A Gaussian prior centered on that point favors nearby positions. The model learns a separate width for each point and attention head.

Training combines reconstruction of the entire input window with two opposing objectives. The prior learns to match the attention distribution, while attention learns to diverge from the prior. The symmetric KL divergence between the two distributions measures this association discrepancy at each point.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Weight the last point’s squared reconstruction error by the last position’s softmax weight over the negative discrepancies. Let $D_i$ be the symmetric KL discrepancy at position $i$, averaged over heads and summed over layers, and $\tau$ be `temperature`. Only the last reconstruction $\hat W_{t,L}$ contributes an error term.

$$
s_t = \frac{\exp(-\tau D_L)}{\sum_{i=1}^{L}\exp(-\tau D_i)}\left(x_t-\hat W_{t,L}\right)^2
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `100` | Sliding window length in points. |
| `d_model` | `512` | Width of each attention layer’s representation. |
| `n_heads` | `8` | Number of attention heads per encoder layer. |
| `e_layers` | `3` | Number of stacked encoder layers. |
| `d_ff` | `512` | Hidden width of the feed-forward layers. |
| `dropout_rate` | `0.0` | Dropout probability during training. |
| `epochs` | `10` | Maximum number of training epochs. |
| `lr` | `0.0001` | Base learning rate for the Adam decay schedule. |
| `k` | `3.0` | Weight of the discrepancy term in the minimax training loss. |
| `temperature` | `50.0` | Scales discrepancies before softmax. Higher values concentrate weight on points with smaller discrepancies. |
| `early_stop_patience` | `3` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `batch_size` | `256` | Number of windows per batch. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Xu et al. (2022), Anomaly Transformer — Time Series Anomaly Detection with Association Discrepancy](https://arxiv.org/abs/2110.02642)
