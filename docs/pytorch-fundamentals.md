# PyTorch Fundamentals

Run the learning example from the repository root:

```bash
python experiments/pytorch_fundamentals.py
```

Run its checks:

```bash
python -m unittest discover -s tests -v
```

## What it demonstrates

- A tensor is a multidimensional array used for PyTorch calculations.
- A tensor's `shape` describes the size of each dimension.
- Indexing can select a row, column, or another subset.
- Broadcasting lets PyTorch apply a smaller tensor across a larger tensor.
- `tensor.numpy()` and `torch.tensor()` convert between NumPy and PyTorch.
- `requires_grad=True` tracks operations for automatic differentiation.
- Calling `backward()` computes gradients for a scalar result.

For `y = sum(x ** 2)`, the gradient is `2x`. With `x = [1, 2, 3]`, the
gradient is `[2, 4, 6]`.
