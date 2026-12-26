import unittest

import torch

from experiments.positional_embeddings import (
    add_positional_embeddings,
    create_position_embedding_layer,
)


class PositionalEmbeddingTests(unittest.TestCase):
    def test_adds_the_position_vector_and_preserves_sequence_shape(self) -> None:
        token_embeddings = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        position_layer = create_position_embedding_layer(
            max_sequence_length=3,
            embedding_dimension=2,
        )
        with torch.no_grad():
            position_layer.weight.copy_(
                torch.tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
            )

        combined = add_positional_embeddings(token_embeddings, position_layer)

        self.assertEqual(tuple(combined.shape), (2, 2))
        torch.testing.assert_close(
            combined,
            torch.tensor([[11.0, 22.0], [33.0, 44.0]]),
        )

    def test_different_positions_add_different_position_vectors(self) -> None:
        token_embeddings = torch.ones((2, 3))
        position_layer = create_position_embedding_layer(2, 3)
        with torch.no_grad():
            position_layer.weight.copy_(
                torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
            )

        combined = add_positional_embeddings(token_embeddings, position_layer)

        self.assertFalse(torch.equal(combined[0], combined[1]))

    def test_sequence_longer_than_context_is_rejected(self) -> None:
        token_embeddings = torch.zeros((3, 2))
        position_layer = create_position_embedding_layer(2, 2)

        with self.assertRaisesRegex(ValueError, "maximum length"):
            add_positional_embeddings(token_embeddings, position_layer)

    def test_embedding_dimension_mismatch_is_rejected(self) -> None:
        token_embeddings = torch.zeros((2, 3))
        position_layer = create_position_embedding_layer(4, 2)

        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            add_positional_embeddings(token_embeddings, position_layer)

    def test_backpropagation_updates_position_gradients(self) -> None:
        token_embeddings = torch.ones((2, 3), requires_grad=True)
        position_layer = create_position_embedding_layer(4, 3)

        combined = add_positional_embeddings(token_embeddings, position_layer)
        combined.square().mean().backward()

        gradients = position_layer.weight.grad
        self.assertIsNotNone(gradients)
        self.assertGreater(torch.count_nonzero(gradients).item(), 0)
        self.assertTrue(torch.equal(gradients[2:], torch.zeros_like(gradients[2:])))


if __name__ == "__main__":
    unittest.main()
