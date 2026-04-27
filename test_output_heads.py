import unittest

from output_heads import EncoderOutputHeads


class OutputHeadsTest(unittest.TestCase):
    def test_all_heads_return_expected_surfaces(self):
        heads = EncoderOutputHeads(input_dimension=4)
        output = heads.forward(
            [0.1, -0.2, 0.3, -0.4],
            "best running shoe for under $80",
            ["best", "running", "shoe", "for", "under", "$80"],
        )

        self.assertEqual(len(output["category"]), 6)
        self.assertAlmostEqual(sum(output["category"].values()), 1.0)
        self.assertEqual(
            output["constraint"]["extraction"],
            {"price_min": None, "price_max": 80.0},
        )
        self.assertIn("best", output["quality"]["signals_present"])
        self.assertEqual(output["negation"]["terms"], [])

    def test_constraint_extractor_handles_price_max_phrases(self):
        heads = EncoderOutputHeads(input_dimension=2)
        query_vector = [0.0, 0.0]

        under_output = heads.constraint.forward(query_vector, "under $80")
        less_than_output = heads.constraint.forward(query_vector, "less than $100")

        self.assertEqual(
            under_output["extraction"],
            {"price_min": None, "price_max": 80.0},
        )
        self.assertEqual(
            less_than_output["extraction"],
            {"price_min": None, "price_max": 100.0},
        )

    def test_constraint_extractor_handles_around_and_between(self):
        heads = EncoderOutputHeads(input_dimension=2)
        query_vector = [0.0, 0.0]

        around_output = heads.constraint.forward(query_vector, "around $50")
        between_output = heads.constraint.forward(query_vector, "between $40-$60")

        self.assertEqual(
            around_output["extraction"],
            {"price_min": 50.0, "price_max": 50.0, "around": 50.0},
        )
        self.assertEqual(
            between_output["extraction"],
            {"price_min": 40.0, "price_max": 60.0},
        )

    def test_quality_signal_extractor_decodes_query_words(self):
        heads = EncoderOutputHeads(input_dimension=2)
        output = heads.quality.forward(
            [0.0, 0.0],
            ["cheap", "laptop", "that", "actually", "lasts"],
        )

        self.assertIn("long_lasting", output["signals_present"])

    def test_negation_detector_extracts_negated_term(self):
        heads = EncoderOutputHeads(input_dimension=2)
        output = heads.negation.forward(
            [0.0, 0.0],
            ["something", "warm", "not", "too", "bulky"],
        )

        self.assertEqual(len(output["terms"]), 1)
        self.assertEqual(output["terms"][0]["term"], "bulky")
        self.assertGreaterEqual(output["terms"][0]["confidence"], 0.0)
        self.assertLessEqual(output["terms"][0]["confidence"], 1.0)


if __name__ == "__main__":
    unittest.main()
