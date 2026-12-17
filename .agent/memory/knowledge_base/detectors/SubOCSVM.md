---
name: SubOCSVM
family: traditional
paradigm: one_class
modeling_granularity: sliding_window
scoring_basis: distance
scoring_scope: window
description: SubOCSVM arranges the observed values in the input window into a feature vector in chronological order, maps the vector into a feature space using a kernel, and trains a one-class support vector machine to learn a boundary around normal temporal patterns. It measures anomaly severity by determining which side of the boundary the input window lies on and how far it lies from that boundary.
---

# SubOCSVM

## Mechanism

SubOCSVM represents each input window as a vector of observed values in chronological order. The default radial basis function kernel assigns high similarity to windows whose values are close at corresponding positions.

In the feature space defined by the kernel, training finds a hyperplane that separates most training windows from the origin while allowing some violations. The training windows with nonzero weights become support vectors. Their similarities to a new input window determine where it falls relative to the boundary.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). The score at $t$ is the negative of the one-class SVM decision value for the entire window. With support windows $U_i$, learned coefficients $\alpha_i$, kernel $K$ and boundary offset $\rho$, the score is positive outside the learned boundary.

$$
s_t = \rho - \sum_i \alpha_i K(U_i,W_t)
$$

The first $L-1$ scores are zero.

## Preprocessing

`StandardScaler`

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `64` | Sliding window length in points. Also determines the default kernel scale. |
| `kernel` | `"rbf"` | Kernel used to compare windows, such as `rbf`, `linear`, `poly` or `sigmoid`. |
| `degree` | `3` | Degree of the polynomial kernel. |
| `gamma` | `"auto"` | Kernel coefficient for RBF, polynomial and sigmoid kernels. `auto` uses `1 / win_len`. |
| `coef0` | `0.0` | Additive constant in polynomial and sigmoid kernels. |
| `tol` | `0.001` | Convergence tolerance for the solver. |
| `nu` | `0.5` | Upper bound on the training error fraction and lower bound on the support vector fraction. |
| `shrinking` | `true` | Temporarily remove inactive variables during optimization. |
| `cache_size` | `200` | Kernel cache size in MB. |
| `verbose` | `false` | Enable solver progress messages. |
| `max_iter` | `-1` | Solver iteration limit. `-1` removes the limit. |

## References

[Schölkopf et al. (2001), Estimating the Support of a High-Dimensional Distribution](https://research.google/pubs/estimating-the-support-of-a-high-dimensional-distribution/) · [Sliding-window variant in TSB-AD, Appendix B.2](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=22)
