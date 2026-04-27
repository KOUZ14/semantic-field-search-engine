import unittest

from embeddings import WordEmbeddingTable
from encoder import EncoderBlock, matrix_multiply, relu, relu_matrix


class EncoderBlockTest(unittest.TestCase):
    def test_matrix_multiply_is_calculated_by_hand(self):
        result = matrix_multiply(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ],
            [
                [7.0, 8.0],
                [9.0, 10.0],
                [11.0, 12.0],
            ],
        )

        self.assertEqual(result, [[58.0, 64.0], [139.0, 154.0]])

    def test_matrix_multiply_rejects_incompatible_shapes(self):
        with self.assertRaises(ValueError):
            matrix_multiply([[1.0, 2.0]], [[1.0, 2.0]])

    def test_relu_keeps_positive_values_and_zeros_negative_values(self):
        self.assertEqual(relu(-3.0), 0.0)
        self.assertEqual(relu(0.0), 0.0)
        self.assertEqual(relu(2.5), 2.5)

    def test_relu_matrix_applies_relu_to_every_value(self):
        self.assertEqual(
            relu_matrix(
                [
                    [-1.0, 2.0],
                    [3.0, -4.0],
                ]
            ),
            [
                [0.0, 2.0],
                [3.0, 0.0],
            ],
        )

    def test_encoder_returns_expected_shapes(self):
        embedding_table = WordEmbeddingTable(
            {"<UNK>": 0, "a": 1, "b": 2},
            dimension=4,
            seed=3,
        )
        encoder = EncoderBlock(
            embedding_table,
            embedding_dimension=4,
            hidden_dimension=3,
            seed=5,
        )

        trace = encoder.encode([1, 2])

        self.assertEqual(len(trace["embeddings"]), 2)
        self.assertEqual(len(trace["embeddings"][0]), 4)
        self.assertEqual(len(trace["attention_weights"]), 2)
        self.assertEqual(len(trace["attention_weights"][0]), 2)
        self.assertEqual(len(trace["feedforward_hidden_raw"]), 2)
        self.assertEqual(len(trace["feedforward_hidden_raw"][0]), 3)
        self.assertEqual(len(trace["feedforward_output"]), 2)
        self.assertEqual(len(trace["feedforward_output"][0]), 4)
        self.assertEqual(len(trace["query_vector"]), 4)

    def test_empty_input_returns_one_zero_query_vector(self):
        embedding_table = WordEmbeddingTable(
            {"<UNK>": 0},
            dimension=4,
            seed=3,
        )
        encoder = EncoderBlock(
            embedding_table,
            embedding_dimension=4,
            hidden_dimension=3,
            seed=5,
        )

        trace = encoder.encode([])

        self.assertEqual(trace["query_vector"], [0.0, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
