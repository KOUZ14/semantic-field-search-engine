import json
import unittest

from model.heads import NegationSpanHead, QualityPresenceHead
from model.trainer import Trainer


class QualityPresenceHeadTest(unittest.TestCase):
    def setUp(self):
        self.labels = [
            "best",
            "durable",
            "long lasting",
            "comfortable",
            "lightweight",
            "cheap",
            "travel friendly",
            "travel size",
            "compact",
            "portable",
        ]
        self.head = QualityPresenceHead(self.labels)

    def test_best_query_only_outputs_best(self):
        self.assertEqual(
            self.head.predict("best running shoe under $80"),
            ["best"],
        )

    def test_durable_and_lasts_outputs_two_grounded_labels(self):
        self.assertEqual(
            self.head.predict("durable laptop that lasts doesnt overheat"),
            ["durable", "long lasting"],
        )

    def test_comfortable_and_lightweight_are_extracted(self):
        self.assertEqual(
            self.head.predict("something comfortable and lightweight for hiking"),
            ["comfortable", "lightweight"],
        )

    def test_cheap_headphones_only_outputs_cheap(self):
        self.assertEqual(
            self.head.predict("cheap headphones"),
            ["cheap"],
        )

    def test_travel_stroller_has_no_explicit_quality_signal(self):
        self.assertEqual(self.head.predict("travel stroller"), [])

    def test_trained_quality_vocabulary_has_full_lexicon_coverage(self):
        with open("data/best_weights.json", "r", encoding="utf-8") as file:
            payload = json.load(file)
        head = QualityPresenceHead(payload["quality_vocabulary"])

        self.assertGreaterEqual(len(payload["quality_vocabulary"]), 114)
        self.assertIn("comfortable", payload["quality_vocabulary"])
        self.assertIn("long_lasting", payload["quality_vocabulary"])
        self.assertEqual(set(head.lexicon), set(payload["quality_vocabulary"]))


class NegationSpanHeadTest(unittest.TestCase):
    def setUp(self):
        self.trainer = Trainer()
        self.head = NegationSpanHead(
            [
                "nike",
                "down fill",
                "subscription",
            ],
            tokenizer=self.trainer.tokenizer,
        )

    def predict(self, query):
        return self.head.predict(self.trainer.tokenizer.encode(query))

    def test_negation_marker_maps_single_token_label(self):
        self.assertEqual(
            self.predict("running shoe not nike under $80"),
            ["nike"],
        )

    def test_without_marker_maps_multi_token_label(self):
        self.assertEqual(
            self.predict("waterproof jacket without down fill"),
            ["down fill"],
        )

    def test_dont_marker_maps_label_in_short_span(self):
        self.assertEqual(
            self.predict("laptop dont want subscription"),
            ["subscription"],
        )

    def test_no_marker_returns_empty_without_span_mapping(self):
        self.assertEqual(self.predict("best headphones"), [])
        self.assertEqual(self.predict("comfortable chair"), [])
        self.assertEqual(self.predict("something warm"), [])

    def test_less_than_price_is_not_a_negation_marker(self):
        self.assertEqual(self.predict("backpack less than $90"), [])

    def test_public_stages_are_accessible(self):
        token_ids = self.trainer.tokenizer.encode("running shoe not nike under $80")
        markers = self.head.detect_markers(token_ids)
        spans = self.head.extract_spans(token_ids, markers)

        self.assertEqual(markers, [("not", 2)])
        self.assertEqual(spans, [["nike"]])
        self.assertEqual(self.head.map_to_labels(spans), ["nike"])


if __name__ == "__main__":
    unittest.main()
