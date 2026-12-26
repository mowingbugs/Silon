"""A small character-level tokenizer for learning text encoding."""

from __future__ import annotations

from collections.abc import Iterable


class CharacterTokenizer:
    """Map characters to stable IDs, using ID 0 for unknown characters."""

    UNKNOWN_TOKEN = "<unk>"
    UNKNOWN_ID = 0

    def __init__(self, training_text: str) -> None:
        characters = sorted(set(training_text))
        self._vocabulary = (self.UNKNOWN_TOKEN, *characters)
        self._token_to_id = {
            token: token_id for token_id, token in enumerate(self._vocabulary)
        }

    @property
    def vocabulary(self) -> tuple[str, ...]:
        return self._vocabulary

    def encode(self, text: str) -> list[int]:
        """Convert each character to its vocabulary ID."""
        return [
            self._token_to_id.get(character, self.UNKNOWN_ID) for character in text
        ]

    def decode(self, token_ids: Iterable[int]) -> str:
        """Convert token IDs back to characters, or the marker for unknown IDs."""
        decoded_tokens: list[str] = []
        for token_id in token_ids:
            if not 0 <= token_id < len(self._vocabulary):
                raise ValueError(f"token ID out of range: {token_id}")
            decoded_tokens.append(self._vocabulary[token_id])
        return "".join(decoded_tokens)


def main() -> None:
    training_text = "hello, world!"
    tokenizer = CharacterTokenizer(training_text)
    token_ids = tokenizer.encode(training_text)
    unknown_ids = tokenizer.encode("?")

    print(f"vocabulary: {tokenizer.vocabulary}")
    print(f"encoded text: {token_ids}")
    print(f"decoded text: {tokenizer.decode(token_ids)}")
    print(f"unknown character IDs: {unknown_ids}")
    print(f"unknown character decoded: {tokenizer.decode(unknown_ids)}")


if __name__ == "__main__":
    main()
