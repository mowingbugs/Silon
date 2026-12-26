"""Train a linear model on synthetic data to demonstrate a PyTorch training loop."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TrainingResult:
    initial_loss: float
    final_loss: float
    learned_weight: float
    learned_bias: float


def train_linear_regression(
    epochs: int = 100,
    learning_rate: float = 0.1,
) -> TrainingResult:
    """Fit y = 3x + 2 with a one-layer model and full-batch gradient descent."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    inputs = torch.linspace(-1.0, 1.0, steps=101).unsqueeze(1)
    targets = 3.0 * inputs + 2.0

    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()

    loss_function = torch.nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    initial_loss = loss_function(model(inputs), targets).item()

    for _ in range(epochs):
        optimizer.zero_grad()
        predictions = model(inputs)
        loss = loss_function(predictions, targets)
        loss.backward()
        optimizer.step()

    final_loss = loss_function(model(inputs), targets).item()
    return TrainingResult(
        initial_loss=initial_loss,
        final_loss=final_loss,
        learned_weight=model.weight.item(),
        learned_bias=model.bias.item(),
    )


def main() -> None:
    result = train_linear_regression()
    print(f"initial loss: {result.initial_loss:.6f}")
    print(f"final loss: {result.final_loss:.6f}")
    print(f"learned weight: {result.learned_weight:.4f} (target: 3.0)")
    print(f"learned bias: {result.learned_bias:.4f} (target: 2.0)")


if __name__ == "__main__":
    main()
