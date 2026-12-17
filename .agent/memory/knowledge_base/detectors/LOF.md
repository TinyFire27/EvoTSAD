---
name: LOF
family: traditional
paradigm: density
modeling_granularity: point
scoring_basis: density
scoring_scope: point
description: LOF finds nearest neighbors based on numerical distances between observed values and uses reachability distances to estimate the local density around each observed value. It measures anomaly severity by comparing the local density of an observed value with those of its neighbors, with lower relative density indicating a more severe anomaly.
---

# LOF

## Mechanism

LOF finds the $k$ training values closest to an observed value by absolute difference. Points far apart in time can therefore be neighbors.

Each neighbor has a local radius equal to its distance to its own $k$-th nearest neighbor. LOF uses this radius as a lower bound on the distance to that neighbor. It calls the adjusted distance the reachability distance. Taking the reciprocal of the mean reachability distance gives the local density.

### Anomaly Score Calculation

For point $t$, find the $k$ nearest training points $N_k(x_t)$. The score is their mean local reachability density divided by that of $x_t$, where $\rho$ denotes local reachability density.

$$
s_t = \frac{1}{k}\sum_{u\in N_k(x_t)}\frac{\rho(u)}{\rho(x_t)}
$$

## Preprocessing

None.

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `n_neighbors` | `20` | Number of neighbors used to estimate and compare local densities. |
| `contamination` | `0.1` | Expected outlier fraction used to set the decision threshold. Leaves the raw scores unchanged. |

## References

[Breunig et al. (2000), LOF — Identifying Density-Based Local Outliers](https://cs.fit.edu/~pkc/ml/related/breunig00sigmod.pdf)
