---
name: IForest
family: traditional
paradigm: isolation
modeling_granularity: point
scoring_basis: isolation
scoring_scope: point
description: IForest builds an ensemble of isolation trees by recursively partitioning the feature space using randomly selected features and split thresholds, exploiting the tendency of anomalous observed values to be easier to isolate. It measures anomaly severity using the average path length required to isolate an observed value, with shorter paths indicating a more severe anomaly.
---

# IForest

## Mechanism

Each isolation tree starts with a random draw of training windows. At each split, the tree selects a position in the input window and a threshold within the range of observed values at that position. The threshold divides the training windows into two groups, which the tree partitions recursively.

With the default window length of one, the trees isolate individual observed values. Longer input windows let successive splits test combinations of observed values at different positions.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). With $L=1$, the input is $x_t$ alone. The score at $t$ uses the mean adjusted path length $\bar h(W_t)$ across trees, normalized by the expected path length $c(m)$ for $m$ samples per tree. Subtract the isolation threshold $b$ set by `contamination`.

$$
s_t = 2^{-\bar h(W_t)/c(m)} - b
$$

The first $L-1$ scores are zero.

## Preprocessing

None.

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `1` | Points per sample. With `win_len=1` each point is scored independently. Larger windows use one feature per lag. |
| `n_estimators` | `100` | Number of trees used to average path lengths. |
| `max_samples` | `"auto"` | Number or fraction of training samples per tree. `auto` uses at most 256. |
| `contamination` | `0.1` | Expected outlier fraction used to set the score offset. Shifts scores without changing their ranking. |
| `max_features` | `1.0` | Number or fraction of lag features sampled per tree. |
| `bootstrap` | `false` | Sample training windows with replacement when enabled. |
| `n_jobs` | `1` | Number of parallel workers. Use `-1` for all available CPUs. |
| `verbose` | `0` | Verbosity of the training log. |
| `normalize` | `true` | Scale each lag feature using training statistics. |
| `scale_mode` | `"zscore"` | Scaling method when normalization is enabled, either `zscore` or `minmax`. |
| `seed` | `0` | Random seed. The task seed overrides this value. |

## References

[Liu et al. (2008), Isolation Forest](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf)
