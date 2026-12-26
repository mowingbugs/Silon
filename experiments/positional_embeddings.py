"""Add learned position vectors to token embeddings."""

from __future__ import annotations

import torch

from experiments.character_tokenizer import CharacterTokenizer
from experiments.token_embeddings import create_embedding_layer, embed_token_ids


def create_position_embedding_layer(
    max_sequence_length: int,
    embedding_dimension: int,
) -> torch.nn.Embedding:
    """Create one trainable position vector for each sequence position."""
    if max_sequence_length < 1:
        raise ValueError("max_sequence_length must be at least 1")
    if embedding_dimension < 1:
        raise ValueError("embedding_dimension must be at least 1")

    return torch.nn.Embedding(max_sequence_length, embedding_dimension)


def add_positional_embeddings(
    token_embeddings: torch.Tensor,
    position_embedding_layer: torch.nn.Embedding,
) -> torch.Tensor:
    """Add a learned position vector to each token vector in a sequence."""
    if token_embeddings.ndim != 2:
        raise ValueError("token_embeddings must have shape (sequence_length, dimension)")

    sequence_length, embedding_dimension = token_embeddings.shape
    if embedding_dimension != position_embedding_layer.embedding_dim:
        raise ValueError("token and position embedding dimensions must match")
    if sequence_length > position_embedding_layer.num_embeddings:
        raise ValueError("sequence exceeds the configured maximum length")

    position_ids = torch.arange(sequence_length, device=token_embeddings.device)
    return token_embeddings + position_embedding_layer(position_ids)


def main() -> None:
    training_text = "hello, world!"
    tokenizer = CharacterTokenizer(training_text)
    embedding_dimension = 4
    token_embedding_layer = create_embedding_layer(
        len(tokenizer.vocabulary),
        embedding_dimension,
    )
    position_embedding_layer = create_position_embedding_layer(
        max_sequence_length=32,
        embedding_dimension=embedding_dimension,
    )

    token_ids = tokenizer.encode(training_text)
    token_embeddings = embed_token_ids(token_ids, token_embedding_layer)
    combined_embeddings = add_positional_embeddings(
        token_embeddings,
        position_embedding_layer,
    )
    loss = combined_embeddings.square().mean()
    loss.backward()

    print(f"sequence length: {len(token_ids)}")
    print(f"embedding dimension: {embedding_dimension}")
    print(f"combined tensor shape: {tuple(combined_embeddings.shape)}")
    print(f"example combined vector: {combined_embeddings[0].detach().tolist()}")
    print(f"example loss: {loss.item():.6f}")
    print(
        "position gradient shape: "
        f"{tuple(position_embedding_layer.weight.grad.shape)}"
    )


if __name__ == "__main__":
    main()
