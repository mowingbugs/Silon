# Token Embeddings

Run the example as a module from the repository root:

```bash
python -m experiments.token_embeddings
```

Run all project checks:

```bash
python -m unittest discover -s tests -v
```

## How it works

The character tokenizer assigns each character an integer ID. A PyTorch
`Embedding` layer uses each ID as an index into a trainable table of vectors.
For a sequence of `N` IDs and embedding dimension `D`, the result has shape
`(N, D)`.

Each vocabulary entry has its own vector; the same ID always looks up the same
vector in a layer. Because the table is a model parameter, backpropagation
computes gradients for the vectors that were used. During model training, an
optimizer uses those gradients to update them. The example uses a simple
synthetic loss only to demonstrate gradient flow; these vectors are not
meaningful language representations yet.

This exercise does not add positional information. The model will need a later
milestone for positions and sequence order before self-attention.
