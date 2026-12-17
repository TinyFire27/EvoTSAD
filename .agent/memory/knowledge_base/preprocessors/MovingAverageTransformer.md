---
name: MovingAverageTransformer
description: MovingAverageTransformer smooths each time point by averaging the current and preceding observed values in a trailing window. At the start of each segment, it uses only the values available so far, preserving the original time index.
---

# MovingAverageTransformer

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `window_length` | **Required** | Maximum number of consecutive time points to average, including the current point. Must be an integer of at least 2. |
