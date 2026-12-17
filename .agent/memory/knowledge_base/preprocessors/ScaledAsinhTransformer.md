---
name: ScaledAsinhTransformer
description: ScaledAsinhTransformer centers and scales observed values using the median and median absolute deviation, then applies the inverse hyperbolic sine to compress large positive and negative values.
---

# ScaledAsinhTransformer

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `mad_normalization_factor` | `1.4826` | Multiply the training median absolute deviation (MAD) by this factor to obtain the scale divisor. The default estimates the standard deviation for Gaussian data. A zero MAD causes division by zero. |
