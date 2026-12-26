# Character-Level Tokenizer

Run the example from the repository root:

```bash
python experiments/character_tokenizer.py
```

Run all project checks:

```bash
python -m unittest discover -s tests -v
```

## How it works

The tokenizer builds a deterministic vocabulary from the unique characters in
its training text. Characters are sorted, and ID `0` is reserved for the
unknown-token marker `<unk>`. Encoding replaces each character with its ID;
decoding maps IDs back to characters. A character absent from the training
vocabulary encodes as `<unk>`'s ID and decodes to the marker.

This character-level tokenizer is a learning step, not a production tokenizer:
it does not combine characters into words or subword units.
