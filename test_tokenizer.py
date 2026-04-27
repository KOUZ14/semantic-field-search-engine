import unittest

from tokenizer import SearchTokenizer


TRAINING_SENTENCES = [
    "Best running shoe for under $80.",
    "Something warm to wear hiking, not too bulky.",
    "Cheap laptop that actually lasts!",
    "Water-resistant jacket at 20% off isn't too bulky.",
    "Women's trail-running shoes won't slip.",
]


class SearchTokenizerTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SearchTokenizer()
        self.tokenizer.build_vocabulary(TRAINING_SENTENCES)

    def test_required_queries_encode_to_expected_ids(self):
        cases = {
            "best running shoe for under $80": [1, 2, 3, 4, 5, 6],
            "something warm to wear hiking not too bulky": [
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
            ],
            "cheap laptop that actually lasts": [15, 16, 17, 18, 19],
        }

        for query, expected_ids in cases.items():
            self.assertEqual(self.tokenizer.encode(query), expected_ids)

    def test_special_cases_are_tokenized(self):
        self.assertEqual(
            self.tokenizer.tokenize("$80 20% water-resistant isn't"),
            ["$80", "20%", "water-resistant", "water", "resistant", "is", "n't"],
        )

    def test_unknown_tokens_and_unknown_ids_decode_to_unknown(self):
        self.assertEqual(self.tokenizer.encode("premium breathable socks"), [0, 0, 0])
        self.assertEqual(self.tokenizer.decode([999]), ["<UNK>"])


if __name__ == "__main__":
    unittest.main()
