---
name: LogTransformer
description: LogTransformer applies a natural logarithm to observed values after an optional shift and rescaling.
---

# LogTransformer

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `offset` | `0` | Constant added to each observed value before scaling. |
| `scale` | `1` | Multiplier applied after the shift. The logarithm requires `scale * (x + offset) > 0` for every observed value `x`. |
