---
name: HBOS
family: traditional
paradigm: density
modeling_granularity: point
scoring_basis: density
scoring_scope: point
description: HBOS divides the range of observed values into histogram bins and estimates the probability density in each bin from the frequency of observed values it contains. It measures anomaly severity using the probability density of the bin containing the observed value, with lower density indicating a more severe anomaly.
---

# HBOS

## Mechanism

HBOS divides the range of observed values in the training series into equal-width bins. It estimates the density in each bin by dividing the fraction of training points in that bin by its width. The bin boundaries stay fixed after training, so the same observed value maps to the same density regardless of the surrounding time points.

### Anomaly Score Calculation

For point $t$, look up the histogram density $h(x_t)$ of its bin. Values up to half a bin width outside the training range use the nearest edge bin. Values farther away use the least dense bin. The score is the negative log of the smoothed density.

$$
s_t = -\log_2\!\left(h(x_t)+0.1\right)
$$

## Preprocessing

None.

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `n_bins` | `10` | Number of equal-width histogram bins. More bins give a finer density estimate. |
| `contamination` | `0.1` | Expected outlier fraction used to set the decision threshold. Leaves the raw scores unchanged. |

## References

[Goldstein and Dengel (2012), Histogram-based Outlier Score (HBOS)](https://www.dfki.de/fileadmin/user_upload/import/6431_HBOS-KI-2012.pdf)
