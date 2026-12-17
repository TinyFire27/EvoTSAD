---
name: Differencer
description: Differencer computes successive differences at a specified lag within each input segment and pads the leading positions with zeros to preserve the series length.
---

# Differencer

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `lag` | `1` | Number of time points between the two values being subtracted. Must be a positive integer. |
| `order` | `1` | Number of differencing passes at the same lag. Must be a positive integer. Each segment starts with `lag * order` zeros. |
