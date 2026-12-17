---
name: KMeansAD
family: traditional
paradigm: clustering
modeling_granularity: sliding_window
scoring_basis: distance
scoring_scope: window
description: KMeansAD arranges the observed values in each input window into a feature vector in chronological order and uses K-means clustering to learn common local temporal patterns, with each cluster center representing a typical pattern. It measures anomaly severity using the distance from the input window to the nearest cluster center, with a greater distance indicating a more severe anomaly.
---

# KMeansAD

## Mechanism

KMeansAD alternates between assigning each training window to its nearest cluster center and updating each center to the position-wise mean of its assigned windows. These updates minimize the sum of squared distances within clusters.

Each center represents a typical sequence of observed values. Because the comparison aligns positions directly, shifting a peak within the input window can change the nearest center even if the peak retains its shape and height.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Assign to $t$ the Euclidean distance from the entire window to the nearest of the $k$ fitted centroids $c_j$.

$$
s_t = \min_{1\leq j\leq k}\|W_t-c_j\|_2
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `100` | Sliding window length in points and dimension of each centroid. |
| `k` | `20` | Number of centroids. Cannot exceed the number of training windows. |
| `seed` | `0` | Random seed. The task seed overrides this value. |

## References

[MacQueen (1967), Some Methods for Classification and Analysis of Multivariate Observations](https://projecteuclid.org/download/pdf_1/euclid.bsmsp/1200512992) · [Sliding-window variant in TSB-AD, Appendix B.2](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=22)
