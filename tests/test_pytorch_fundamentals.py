import unittest

import numpy as np

from experiments.pytorch_fundamentals import (
    calculate_squared_gradient,
    create_tensor_examples,
    round_trip_numpy,
)


class PytorchFundamentalsTests(unittest.TestCase):
    def test_tensor_shape_indexing_and_broadcasting(self) -> None:
        examples = create_tensor_examples()

        self.assertEqual(tuple(examples["matrix"].shape), (2, 3))
        self.assertEqual(examples["first_row"].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(examples["first_column"].tolist(), [1.0, 4.0])
        self.assertEqual(
            examples["broadcast_sum"].tolist(),
            [[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]],
        )

    def test_numpy_round_trip(self) -> None:
        values = round_trip_numpy([1.0, 2.0, 3.0])

        self.assertIsInstance(values, np.ndarray)
        self.assertEqual(values.tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(str(values.dtype), "float32")

    def test_squared_gradient(self) -> None:
        result, gradient = calculate_squared_gradient([1.0, 2.0, 3.0])

        self.assertEqual(result.item(), 14.0)
        self.assertEqual(gradient.tolist(), [2.0, 4.0, 6.0])


if __name__ == "__main__":
    unittest.main()
