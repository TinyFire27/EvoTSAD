---
name: SubPCA
family: traditional
paradigm: subspace
modeling_granularity: sliding_window
scoring_basis: distance
scoring_scope: window
description: SubPCA treats the observed value at each time position in the input window as a separate feature and uses principal component analysis to learn correlations among these features and the main directions in which they vary together. It measures anomaly severity using the distances from the standardized input window vector to the selected principal component vectors.
---

# SubPCA

## Mechanism

SubPCA builds a matrix with one row per training window and one column per time position. It removes constant columns and standardizes each remaining column using its training mean and standard deviation.

Principal component analysis finds orthogonal directions of variation and orders them by decreasing explained variance. When only a subset is selected, SubPCA takes the last directions in this ordering. It uses the component vectors themselves as reference points for the standardized input window.

### Anomaly Score Calculation

For point $t$, use the sliding window $W_t=(x_{t-L+1},\ldots,x_t)$ of length $L$ (`win_len`). Let $z_t$ be the window after removing constant lags and standardizing the remaining lags. Assign to $t$ the sum of Euclidean distances to the trailing component vectors $v_j$ indexed by the selected set $J$. Each divisor $w_j$ is the explained variance ratio floored at machine precision, or 1 if `weighted` is false.

$$
s_t = \sum_{j\in J}\frac{\|z_t-v_j\|_2}{w_j}
$$

The first $L-1$ scores are zero.

## Preprocessing

None.

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `win_len` | `16` | Sliding window length before removing constant lag coordinates. |
| `n_components` | `null` | Number of components to fit before selecting the trailing components for scoring. `null` uses the solver default. |
| `n_selected_components` | `null` | Number of trailing components used for scoring. `null` selects all fitted components. |
| `weighted` | `true` | Enables inverse variance-ratio weighting so low-variance components contribute more. |
| `svd_solver` | `"auto"` | Algorithm for fitting principal components. `auto` selects one from the data shape and component count. |
| `seed` | `0` | Random seed. The task seed overrides this value. |

## References

[Shyu et al., A Novel Anomaly Detection Scheme Based on Principal Component Classifier](https://homepages.laas.fr/owe/METROSEC/DOC/FDM03.pdf) · [Sliding-window variant in TSB-AD, Appendix B.2](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=22)
