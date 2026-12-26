# Positional Embeddings

Run the example as a module from the repository root:

```bash
python -m experiments.positional_embeddings
```

Run all project checks:

```bash
python -m unittest discover -s tests -v
```

## Why positions matter

Token embeddings represent which token appears at each sequence slot. A
learned positional embedding table adds a separate vector for each position,
so the representation includes both token identity and position. This example
adds the two vectors element by element.

The table has a configured maximum sequence length and shares the token
embedding dimension. Sequences longer than that limit are rejected. The
position vectors start as trainable parameters; the example uses a synthetic
loss to demonstrate that gradients reach the positions used.

These are learned absolute position vectors. Relative positions and
self-attention are later topics.
