"""Small examples for learning the PyTorch fundamentals used in Silon."""

from __future__ import annotations

import numpy as np
import torch


def create_tensor_examples() -> dict[str, torch.Tensor]:
    """Create tensors and demonstrate shape, indexing, and broadcasting."""
    matrix = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    row = torch.tensor([10.0, 20.0, 30.0])

    return {
        "matrix": matrix,
        "row": row,
        "first_row": matrix[0],
        "first_column": matrix[:, 0],
        "broadcast_sum": matrix + row,
    }


def round_trip_numpy(values: list[float]) -> np.ndarray:
    """Convert Python values to PyTorch and back to NumPy."""
    tensor = torch.tensor(values, dtype=torch.float32)
    return tensor.numpy()


def calculate_squared_gradient(values: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate y = sum(x^2) and its gradient with respect to x."""
    x = torch.tensor(values, dtype=torch.float32, requires_grad=True)
    y = (x**2).sum()
    y.backward()
    return y.detach(), x.grad.detach()


def main() -> None:
    examples = create_tensor_examples()
    matrix = examples["matrix"]
    broadcast_sum = examples["broadcast_sum"]

    print(f"matrix shape: {tuple(matrix.shape)}")
    print(f"matrix: {matrix.tolist()}")
    print(f"broadcast_sum: {broadcast_sum.tolist()}")

    numpy_values = round_trip_numpy([1.0, 2.0, 3.0])
    print(f"NumPy values: {numpy_values.tolist()} ({numpy_values.dtype})")

    result, gradient = calculate_squared_gradient([1.0, 2.0, 3.0])
    print(f"sum of squares: {result.item()}")
    print(f"gradient: {gradient.tolist()}")


if __name__ == "__main__":
    main()
