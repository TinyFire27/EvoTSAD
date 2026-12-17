---
name: COUTA
family: deep_learning
paradigm: one_class
modeling_granularity: sliding_window
scoring_basis: distance
scoring_scope: window
description: COUTA uses a temporal convolutional network to learn representations of input windows that cluster around a common center for normal temporal patterns, estimates model uncertainty using two branches, and supplements training with synthetic anomalies. It measures anomaly severity using the distances from the representations of the input window to the center of normal patterns, with greater distances indicating a more severe anomaly.
---

# COUTA

## Mechanism

A temporal convolutional network encodes the input window. Two branches map its final hidden state to separate representations. COUTA fixes a common center using the initial training representations. When the branches disagree about their squared distances to that center, the training objective weakens the pull toward the center and penalizes excessive disagreement.

An auxiliary branch learns to distinguish training windows from altered copies. COUTA creates these copies by changing the observed value at the last point of the input window or replacing a trailing segment with a constant.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Encode the entire window with both representation heads. The score at $t$ is the sum of the squared distances from the two representations $r_1(W_t)$ and $r_2(W_t)$ to the fixed center $c$.

$$
s_t = \|r_1(W_t)-c\|_2^2 + \|r_2(W_t)-c\|_2^2
$$

The first $L-1$ scores are zero.

## Preprocessing

`MinMaxScaler` → `Imputer(method="linear")`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `64` | Sliding window length in points. |
| `hidden_dims` | `[16, 16, 16]` | Channel width of each temporal convolution block. The list length sets the number of blocks. |
| `epochs` | `40` | Maximum number of training epochs. |
| `batch_size` | `64` | Number of windows per batch. |
| `lr` | `0.0001` | Adam learning rate. |
| `emb_dim` | `16` | Width of each representation compared with the center. |
| `rep_hidden` | `16` | Hidden width of each representation head. |
| `pretext_hidden` | `16` | Hidden width of the auxiliary anomaly classifier. |
| `dropout` | `0.0` | Dropout probability during training. |
| `alpha` | `0.1` | Weight of the auxiliary calibration loss during training. |
| `neg_batch_ratio` | `0.2` | Fraction of the batch size used to generate synthetic negative examples. |
| `early_stop_patience` | `7` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Xu et al., Calibrated One-class Classification for Unsupervised Time Series Anomaly Detection](https://arxiv.org/abs/2207.12201)
