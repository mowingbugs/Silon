import unittest

from experiments.linear_regression import train_linear_regression


class LinearRegressionTests(unittest.TestCase):
    def test_training_reduces_loss_and_recovers_parameters(self) -> None:
        result = train_linear_regression()

        self.assertLess(result.final_loss, result.initial_loss * 0.01)
        self.assertAlmostEqual(result.learned_weight, 3.0, delta=0.01)
        self.assertAlmostEqual(result.learned_bias, 2.0, delta=0.01)

    def test_invalid_training_settings_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "epochs"):
            train_linear_regression(epochs=0)
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            train_linear_regression(learning_rate=0.0)


if __name__ == "__main__":
    unittest.main()
