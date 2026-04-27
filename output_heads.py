"""Four plain-Python output heads for the encoder query vector.

Each head starts with a linear layer:

    output[j] = sum(input[i] * weights[i][j]) + bias[j]

The classifier head applies softmax. Multi-label heads apply sigmoid. The
constraint and negation heads also include tiny decoders that read the original
tokens, because random untrained weights cannot recover literal spans like
"$80" or "bulky" from a pooled vector.
"""

import random
import re

from attention import softmax
from embeddings import TRAINING_SENTENCES, WordEmbeddingTable
from encoder import EncoderBlock
from tokenizer import SearchTokenizer


CATEGORIES = [
    "footwear",
    "clothing",
    "electronics",
    "accessories",
    "outdoor_gear",
    "other",
]

QUALITY_SIGNALS = [
    "best",
    "durable",
    "comfortable",
    "lightweight",
    "warm",
    "long_lasting",
    "quiet",
    "fast",
]


class LinearLayer:
    """A simple matrix multiply plus bias."""

    def __init__(self, input_dimension, output_dimension, seed):
        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        self.random_generator = random.Random(seed)
        self.weights = self._build_weights()
        self.bias = self._build_bias()

    def _build_weights(self):
        weights = []

        for _ in range(self.input_dimension):
            row = []

            for _ in range(self.output_dimension):
                row.append(self.random_generator.uniform(-0.20, 0.20))

            weights.append(row)

        return weights

    def _build_bias(self):
        bias = []

        for _ in range(self.output_dimension):
            bias.append(self.random_generator.uniform(-0.05, 0.05))

        return bias

    def forward(self, vector):
        if len(vector) != self.input_dimension:
            raise ValueError(
                "LinearLayer expected vector length "
                f"{self.input_dimension}, got {len(vector)}"
            )

        output = []

        for output_index in range(self.output_dimension):
            total = self.bias[output_index]

            for input_index in range(self.input_dimension):
                total = total + (
                    vector[input_index] * self.weights[input_index][output_index]
                )

            output.append(total)

        return output


def sigmoid(value):
    return 1.0 / (1.0 + pow(2.718281828459045, -value))


class CategoryClassifierHead:
    """Head 1: one softmax distribution over product categories."""

    def __init__(self, input_dimension, seed=101):
        self.labels = CATEGORIES
        self.linear = LinearLayer(input_dimension, len(self.labels), seed)

    def forward(self, query_vector):
        logits = self.linear.forward(query_vector)
        probabilities = softmax(logits)

        return {
            label: probabilities[index] for index, label in enumerate(self.labels)
        }


class ConstraintExtractorHead:
    """Head 2: price constraint type plus token decoder for literal values."""

    def __init__(self, input_dimension, seed=202):
        self.labels = ["none", "price_min", "price_max", "around", "between"]
        self.linear = LinearLayer(input_dimension, len(self.labels), seed)

    def forward(self, query_vector, raw_query):
        logits = self.linear.forward(query_vector)
        probabilities = softmax(logits)
        decoded = self._decode_price_constraint(raw_query)

        return {
            "type_probabilities": {
                label: probabilities[index]
                for index, label in enumerate(self.labels)
            },
            "extraction": decoded,
        }

    def _decode_price_constraint(self, raw_query):
        text = raw_query.lower()

        between_match = re.search(
            r"\bbetween\s+\$?(\d+(?:\.\d+)?)\s*(?:-|to|and)\s*\$?(\d+(?:\.\d+)?)",
            text,
        )
        if between_match:
            return {
                "price_min": float(between_match.group(1)),
                "price_max": float(between_match.group(2)),
            }

        max_match = re.search(
            r"\b(?:under|less than|below|max|maximum)\s+\$?(\d+(?:\.\d+)?)",
            text,
        )
        if max_match:
            return {
                "price_min": None,
                "price_max": float(max_match.group(1)),
            }

        around_match = re.search(
            r"\b(?:around|about|approximately|roughly)\s+\$?(\d+(?:\.\d+)?)",
            text,
        )
        if around_match:
            price = float(around_match.group(1))
            return {
                "price_min": price,
                "price_max": price,
                "around": price,
            }

        min_match = re.search(
            r"\b(?:over|more than|at least|min|minimum)\s+\$?(\d+(?:\.\d+)?)",
            text,
        )
        if min_match:
            return {
                "price_min": float(min_match.group(1)),
                "price_max": None,
            }

        return None


class QualitySignalExtractorHead:
    """Head 3: independent sigmoid score for each quality signal."""

    def __init__(self, input_dimension, seed=303):
        self.labels = QUALITY_SIGNALS
        self.linear = LinearLayer(input_dimension, len(self.labels), seed)

    def forward(self, query_vector, tokens):
        logits = self.linear.forward(query_vector)
        probabilities = [sigmoid(logit) for logit in logits]
        present_signals = self._decode_quality_signals(tokens)

        return {
            "signal_probabilities": {
                label: probabilities[index]
                for index, label in enumerate(self.labels)
            },
            "signals_present": present_signals,
        }

    def _decode_quality_signals(self, tokens):
        token_set = set(tokens)
        signals = []

        keyword_map = {
            "best": ["best"],
            "durable": ["durable"],
            "comfortable": ["comfortable", "comfy"],
            "lightweight": ["lightweight", "light", "bulky"],
            "warm": ["warm"],
            "long_lasting": ["long-lasting", "long", "lasting", "lasts"],
            "quiet": ["quiet"],
            "fast": ["fast"],
        }

        for signal in self.labels:
            for keyword in keyword_map[signal]:
                if keyword in token_set:
                    signals.append(signal)
                    break

        return signals


class NegationDetectorHead:
    """Head 4: sigmoid confidence plus token decoder for explicit negations."""

    def __init__(self, input_dimension, seed=404):
        self.linear = LinearLayer(input_dimension, 1, seed)

    def forward(self, query_vector, tokens):
        confidence = sigmoid(self.linear.forward(query_vector)[0])
        terms = self._decode_negated_terms(tokens, confidence)

        return {
            "negation_probability": confidence,
            "terms": terms,
        }

    def _decode_negated_terms(self, tokens, confidence):
        terms = []
        negation_markers = {"not", "no", "without", "avoid", "n't"}
        skip_words = {"too", "very", "really", "quite", "a", "an", "the"}

        for index, token in enumerate(tokens):
            if token not in negation_markers:
                continue

            lookahead_index = index + 1
            while lookahead_index < len(tokens) and tokens[lookahead_index] in skip_words:
                lookahead_index = lookahead_index + 1

            if lookahead_index < len(tokens):
                terms.append(
                    {
                        "term": tokens[lookahead_index],
                        "confidence": confidence,
                    }
                )

        return terms


class EncoderOutputHeads:
    """Bundle the four heads that sit above one encoder output vector."""

    def __init__(self, input_dimension):
        self.category = CategoryClassifierHead(input_dimension)
        self.constraint = ConstraintExtractorHead(input_dimension)
        self.quality = QualitySignalExtractorHead(input_dimension)
        self.negation = NegationDetectorHead(input_dimension)

    def forward(self, query_vector, raw_query, tokens):
        return {
            "category": self.category.forward(query_vector),
            "constraint": self.constraint.forward(query_vector, raw_query),
            "quality": self.quality.forward(query_vector, tokens),
            "negation": self.negation.forward(query_vector, tokens),
        }


def _format_probabilities(probabilities):
    return {
        label: round(probability, 4)
        for label, probability in probabilities.items()
    }


def run_demo():
    queries = [
        "best running shoe for under $80",
        "something warm to wear hiking not too bulky",
        "cheap laptop that actually lasts",
        "headphones where i can still hear my surroundings",
    ]

    tokenizer = SearchTokenizer()
    tokenizer.build_vocabulary(TRAINING_SENTENCES + queries)

    embedding_table = WordEmbeddingTable(tokenizer.token_to_id, seed=7)
    encoder = EncoderBlock(embedding_table)
    heads = EncoderOutputHeads(encoder.embedding_dimension)

    print("Four encoder output heads")
    print("Decision: every head begins with a random linear layer over the encoder's pooled vector.")
    print("Decision: category uses softmax because exactly one category should win.")
    print("Decision: quality and negation use sigmoid because multiple signals can be present independently.")
    print(
        "Decision: price values and negated terms are decoded from the raw query text, "
        "because random untrained weights cannot recover literal spans yet."
    )
    print()

    for query in queries:
        tokens = tokenizer.tokenize(query)
        token_ids = tokenizer.encode(query)
        trace = encoder.encode(token_ids)
        output = heads.forward(trace["query_vector"], query, tokens)

        category_probabilities = _format_probabilities(output["category"])
        constraint_probabilities = _format_probabilities(
            output["constraint"]["type_probabilities"]
        )
        quality_probabilities = _format_probabilities(
            output["quality"]["signal_probabilities"]
        )
        negated_terms = []
        for item in output["negation"]["terms"]:
            negated_terms.append(
                {
                    "term": item["term"],
                    "confidence": round(item["confidence"], 4),
                }
            )

        print(f"Query: {query!r}")
        print(f"  tokens: {tokens}")
        print(f"  encoder output vector length: {len(trace['query_vector'])}")
        print(f"  Head 1 category probabilities: {category_probabilities}")
        print(f"  Head 2 price type probabilities: {constraint_probabilities}")
        print(f"  Head 2 extracted constraint: {output['constraint']['extraction']}")
        print(f"  Head 3 signal probabilities: {quality_probabilities}")
        print(f"  Head 3 signals present: {output['quality']['signals_present']}")
        print(
            "  Head 4 negation probability: "
            f"{round(output['negation']['negation_probability'], 4)}"
        )
        print(f"  Head 4 negated terms: {negated_terms}")
        print()


if __name__ == "__main__":
    run_demo()
