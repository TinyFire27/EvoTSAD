---
name: ExponentTransformer
description: ExponentTransformer adds an offset to each observed value and raises the result to a specified power.
---

# ExponentTransformer

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `power` | `0.5` | Exponent applied to each shifted value. The default takes the square root. Fractional powers require nonnegative inputs and negative powers require nonzero inputs. |
| `offset` | `"auto"` | Constant added before exponentiation. `"auto"` shifts each segment independently so that a negative minimum becomes zero, leaving nonnegative segments unchanged. |
