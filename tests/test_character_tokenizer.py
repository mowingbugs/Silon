import unittest

from experiments.character_tokenizer import CharacterTokenizer


class CharacterTokenizerTests(unittest.TestCase):
    def test_known_text_round_trips_with_deterministic_vocabulary(self) -> None:
        tokenizer = CharacterTokenizer("cab")

        self.assertEqual(tokenizer.vocabulary, ("<unk>", "a", "b", "c"))
        self.assertEqual(tokenizer.encode("cab"), [3, 1, 2])
        self.assertEqual(tokenizer.decode([3, 1, 2]), "cab")

    def test_unknown_characters_use_the_unknown_token(self) -> None:
        tokenizer = CharacterTokenizer("abc")

        unknown_ids = tokenizer.encode("x")

        self.assertEqual(unknown_ids, [CharacterTokenizer.UNKNOWN_ID])
        self.assertEqual(tokenizer.decode(unknown_ids), CharacterTokenizer.UNKNOWN_TOKEN)

    def test_empty_text_encodes_and_decodes_to_empty_values(self) -> None:
        tokenizer = CharacterTokenizer("abc")

        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.decode([]), "")

    def test_out_of_range_token_ids_are_rejected(self) -> None:
        tokenizer = CharacterTokenizer("abc")

        with self.assertRaisesRegex(ValueError, "out of range"):
            tokenizer.decode([len(tokenizer.vocabulary)])


if __name__ == "__main__":
    unittest.main()
