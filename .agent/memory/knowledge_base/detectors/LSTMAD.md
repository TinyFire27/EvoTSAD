---
name: LSTMAD
family: deep_learning
paradigm: forecasting
modeling_granularity: sliding_window
scoring_basis: prediction_error
scoring_scope: window
description: LSTMAD uses an LSTM encoder to learn temporal dependencies within the input window and a decoder to recursively predict values at multiple future time points. It measures anomaly severity by comparing predicted values with observed values.
---

# LSTMAD

## Mechanism

The LSTM encoder reads the observed values in the input window in chronological order. Its final hidden and cell states initialize the LSTM decoder. The decoder uses the observed value at the last point of the input window to generate the first predicted value in the prediction window.

Each subsequent step takes the preceding predicted value as input. Training minimizes the mean squared error over the entire prediction window, so errors that propagate through successive predictions also affect learning.

### Anomaly Score Calculation

For point $t$, use the $L$ history points ending at $t-P$ to forecast the next $P$ points, where $L$ is `win_len` and $P$ is `pred_len`. Assign the mean squared error of this single forecast window to its last point $t$. Here $\hat x_{i\mid t-P}$ is the prediction for $i$ made at $t-P$.

$$
s_t = \frac{1}{P}\sum_{i=t-P+1}^{t}\left(x_i-\hat x_{i\mid t-P}\right)^2
$$

The first $L+P-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `batch_size` | `128` | Number of windows per batch. |
| `win_len` | `100` | Number of past points given to the encoder. |
| `h_dim` | `40` | Hidden state width of each encoder and decoder layer. |
| `pred_len` | `5` | Number of predicted points per score. With `pred_len=1` the score is a single squared error. |
| `num_layers` | `2` | Number of stacked LSTM layers in each of the encoder and decoder. |
| `lr` | `0.0008` | Adam learning rate. |
| `epochs` | `50` | Maximum number of training epochs. |
| `early_stop_patience` | `7` | Validation checks without improvement before stopping. Requires validation data. Set to 0 to disable. |
| `early_stop_delta` | `0.0` | Minimum change in validation loss counted as an improvement. |
| `seed` | `0` | Random seed. The task seed overrides this value. |
| `device` | `"cpu"` | Compute device for training and scoring. |

## References

[Malhotra et al. (2015), Long Short Term Memory Networks for Anomaly Detection in Time Series](https://www.esann.org/sites/default/files/proceedings/legacy/es2015-56.pdf)
