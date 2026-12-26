"""Look up trainable vectors for character-tokenizer IDs."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from experiments.character_tokenizer import CharacterTokenizer


def create_embedding_layer(
    vocabulary_size: int,
    embedding_dimension: int,
) -> torch.nn.Embedding:
    """Create one trainable vector for each token in the vocabulary."""
    if vocabulary_size < 1:
        raise ValueError("vocabulary_size must be at least 1")
    if embedding_dimension < 1:
        raise ValueError("embedding_dimension must be at least 1")

    return torch.nn.Embedding(vocabulary_size, embedding_dimension)


def embed_token_ids(
    token_ids: Sequence[int],
    embedding_layer: torch.nn.Embedding,
) -> torch.Tensor:
    """Convert token IDs to a sequence of embedding vectors."""
    indices = torch.tensor(token_ids, dtype=torch.long)
    return embedding_layer(indices)


def main() -> None:
    training_text = "hello, world!"
    tokenizer = CharacterTokenizer(training_text)
    embedding_dimension = 4
    embedding_layer = create_embedding_layer(
        len(tokenizer.vocabulary),
        embedding_dimension,
    )

    token_ids = tokenizer.encode(training_text)
    embeddings = embed_token_ids(token_ids, embedding_layer)
    loss = embeddings.square().mean()
    loss.backward()

    print(f"token count: {len(token_ids)}")
    print(f"vocabulary size: {len(tokenizer.vocabulary)}")
    print(f"embedding dimension: {embedding_dimension}")
    print(f"embedding tensor shape: {tuple(embeddings.shape)}")
    print(f"example token vector: {embeddings[0].detach().tolist()}")
    print(f"example loss: {loss.item():.6f}")
    print(f"embedding gradient shape: {tuple(embedding_layer.weight.grad.shape)}")


if __name__ == "__main__":
    main()
