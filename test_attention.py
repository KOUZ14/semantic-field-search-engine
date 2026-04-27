import unittest

from attention import (
    DEMO_TOKEN_VECTORS,
    DEMO_TOKENS,
    scaled_dot_product_attention,
    softmax,
    strongest_attention_pairs,
    weighted_sum,
)


class AttentionTest(unittest.TestCase):
    def test_softmax_returns_weights_that_add_to_one(self):
        weights = softmax([1.0, 2.0, 3.0])

        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[2], weights[1])
        self.assertGreater(weights[1], weights[0])

    def test_weighted_sum_blends_vectors_dimension_by_dimension(self):
        result = weighted_sum(
            [0.25, 0.75],
            [
                [2.0, 4.0],
                [10.0, 20.0],
            ],
        )

        self.assertEqual(result, [8.0, 16.0])

    def test_attention_returns_one_context_vector_per_input_token(self):
        context_vectors, attention_weights = scaled_dot_product_attention(
            DEMO_TOKEN_VECTORS
        )

        self.assertEqual(len(context_vectors), len(DEMO_TOKEN_VECTORS))
        self.assertEqual(len(attention_weights), len(DEMO_TOKEN_VECTORS))

        for vector in context_vectors:
            self.assertEqual(len(vector), len(DEMO_TOKEN_VECTORS[0]))

    def test_each_attention_row_adds_to_one(self):
        _, attention_weights = scaled_dot_product_attention(DEMO_TOKEN_VECTORS)

        for row in attention_weights:
            self.assertAlmostEqual(sum(row), 1.0)

    def test_demo_learns_expected_hand_built_relationships(self):
        _, attention_weights = scaled_dot_product_attention(DEMO_TOKEN_VECTORS)

        running_index = DEMO_TOKENS.index("running")
        shoe_index = DEMO_TOKENS.index("shoe")
        under_index = DEMO_TOKENS.index("under")
        price_index = DEMO_TOKENS.index("$80")

        self.assertGreater(
            attention_weights[running_index][shoe_index],
            attention_weights[running_index][under_index],
        )
        self.assertGreater(
            attention_weights[under_index][price_index],
            attention_weights[under_index][shoe_index],
        )

    def test_strongest_attention_pairs_omits_self_links(self):
        _, attention_weights = scaled_dot_product_attention(DEMO_TOKEN_VECTORS)

        pairs = strongest_attention_pairs(DEMO_TOKENS, attention_weights, how_many=4)

        for _, from_token, to_token in pairs:
            self.assertNotEqual(from_token, to_token)


if __name__ == "__main__":
    unittest.main()
