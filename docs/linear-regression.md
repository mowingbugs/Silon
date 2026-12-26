# PyTorch Linear Regression

Run the example from the repository root:

```bash
python experiments/linear_regression.py
```

Run all project checks:

```bash
python -m unittest discover -s tests -v
```

## What the training loop does

The example creates input values and target values from `y = 3x + 2`, then
fits a `torch.nn.Linear` model. Each training step:

1. Clears gradients left by the previous step.
2. Runs the model to get predictions.
3. Measures prediction error with mean squared error.
4. Calls `backward()` to calculate parameter gradients.
5. Calls the SGD optimizer to update the model parameters.

The printed final loss should be much lower than the initial loss, and the
learned weight and bias should approach `3` and `2`. The test checks those
outcomes without requiring exact floating-point values.
