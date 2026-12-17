---
name: SubLOF
family: traditional
paradigm: density
modeling_granularity: sliding_window
scoring_basis: density
scoring_scope: window
description: SubLOF arranges the observed values in each input window into a feature vector in chronological order, finds nearest neighbors based on distances between vectors, and uses reachability distances to estimate the local density of temporal patterns. It measures anomaly severity by comparing the local density of the input window with those of its neighbors, with lower relative density indicating a more severe anomaly.
---

# SubLOF

## Mechanism

SubLOF represents each input window as a vector of observed values in chronological order. It finds the $k$ nearest training windows by comparing values at corresponding positions. Rearranging the same values can therefore change which windows qualify as neighbors.

Each neighboring window has a local radius equal to its distance to its own $k$-th nearest neighbor. SubLOF uses this radius as a lower bound on the distance to that window. The reciprocal of the mean of these reachability distances gives the local density of the input window.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Compare its local reachability density $\rho(W_t)$ with that of its $k$ nearest training windows $N_k(W_t)$. Assign the mean density ratio minus the fixed decision threshold of 1.5 to point $t$.

$$
s_t = \frac{1}{k}\sum_{U\in N_k(W_t)}\frac{\rho(U)}{\rho(W_t)} - 1.5
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `8` | Sliding window length in points and dimension of each neighbor search vector. |
| `n_neighbors` | `20` | Number of neighboring windows used to estimate and compare local densities. |
| `algorithm` | `"auto"` | Neighbor search algorithm. `auto` chooses a tree or brute-force search. |
| `metric` | `"minkowski"` | Distance metric between windows. The default Minkowski distance uses exponent 2. |
| `n_jobs` | `4` | Number of parallel workers. Use `-1` for all available CPUs. |

## References

[Breunig et al. (2000), LOF — Identifying Density-Based Local Outliers](https://cs.fit.edu/~pkc/ml/related/breunig00sigmod.pdf) · [Sliding-window variant in TSB-AD, Appendix B.2](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=22)
