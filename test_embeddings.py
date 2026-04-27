import unittest

from embeddings import (
    EMBEDDING_DIMENSION,
    PASTED_VOCABULARY,
    build_tokenizer_from_training_sentences,
    WordEmbeddingTable,
    cosine_similarity,
    dot_product,
)


class WordEmbeddingTableTest(unittest.TestCase):
    def setUp(self):
        self.table = WordEmbeddingTable(PASTED_VOCABULARY, seed=3)

    def test_pasted_vocabulary_matches_tokenizer_vocabulary(self):
        tokenizer = build_tokenizer_from_training_sentences()

        self.assertEqual(PASTED_VOCABULARY, tokenizer.token_to_id)

    def test_every_token_gets_a_64_number_vector(self):
        for token_id in PASTED_VOCABULARY.values():
            self.assertEqual(len(self.table.embedding_for_id(token_id)), 64)

    def test_dot_product_is_calculated_by_hand(self):
        self.assertEqual(dot_product([1, 2, 3], [4, 5, 6]), 32.0)

    def test_dot_product_rejects_different_vector_lengths(self):
        with self.assertRaises(ValueError):
            dot_product([1, 2], [1, 2, 3])

    def test_cosine_similarity_for_same_direction_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 1], [2, 2]), 1.0)

    def test_cosine_similarity_for_opposite_direction_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [-1, 0]), -1.0)

    def test_empty_query_returns_zero_vector(self):
        self.assertEqual(
            self.table.query_embedding([]),
            [0.0 for _ in range(EMBEDDING_DIMENSION)],
        )

    def test_query_embedding_averages_token_vectors(self):
        table = WordEmbeddingTable({"<UNK>": 0, "a": 1, "b": 2}, dimension=3)
        table.embeddings = {
            0: [0.0, 0.0, 0.0],
            1: [2.0, 4.0, 6.0],
            2: [4.0, 8.0, 12.0],
        }

        self.assertEqual(table.query_embedding([1, 2]), [3.0, 6.0, 9.0])


if __name__ == "__main__":
    unittest.main()
