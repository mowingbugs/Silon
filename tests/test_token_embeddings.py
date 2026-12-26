import unittest

import torch

from experiments.character_tokenizer import CharacterTokenizer
from experiments.token_embeddings import create_embedding_layer, embed_token_ids


class TokenEmbeddingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = CharacterTokenizer("cab")
        self.embedding_layer = create_embedding_layer(
            len(self.tokenizer.vocabulary),
            embedding_dimension=3,
        )

    def test_sequence_of_ids_maps_to_one_vector_per_token(self) -> None:
        token_ids = self.tokenizer.encode("cab")

        embeddings = embed_token_ids(token_ids, self.embedding_layer)

        self.assertEqual(tuple(embeddings.shape), (3, 3))

    def test_repeated_token_id_looks_up_the_same_vector(self) -> None:
        token_ids = self.tokenizer.encode("aa")

        embeddings = embed_token_ids(token_ids, self.embedding_layer)

        torch.testing.assert_close(embeddings[0], embeddings[1])

    def test_backpropagation_produces_embedding_gradients(self) -> None:
        token_ids = self.tokenizer.encode("cab")
        embeddings = embed_token_ids(token_ids, self.embedding_layer)

        embeddings.square().mean().backward()

        gradients = self.embedding_layer.weight.grad
        self.assertIsNotNone(gradients)
        self.assertGreater(torch.count_nonzero(gradients).item(), 0)

    def test_invalid_embedding_dimensions_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "vocabulary_size"):
            create_embedding_layer(0, embedding_dimension=3)
        with self.assertRaisesRegex(ValueError, "embedding_dimension"):
            create_embedding_layer(4, embedding_dimension=0)


if __name__ == "__main__":
    unittest.main()
