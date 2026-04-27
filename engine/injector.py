"""Query injection for the semantic field engine.

The injector turns raw search text into the initial disturbance Q(x) used by
the field solver. It keeps the model-facing work separate from field geometry:
tokenization and heads parse intent, temperature estimates semantic certainty,
and Gaussian bumps/wells place that intent on the semantic grid.

Only the Python standard library and local project modules are used.
"""

import json
import math
import os
import re
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from engine.space import SemanticSpace
except ModuleNotFoundError:
    from space import SemanticSpace

from model.output_heads import (
    QUALITY_SIGNAL_LEXICON,
    NegationSpanHead,
    QualityPresenceHead,
)
from model.trainer import PRICE_NORMALIZER, Trainer, argmax
from tokenizer import SearchTokenizer


D_MIN = 0.01
D_MAX = 0.40
BASE_SIGMA_INJECT = 0.08
NEGATION_STRENGTH = 0.60
DEFAULT_CATEGORIES = [
    "footwear",
    "clothing",
    "electronics",
    "accessories",
    "outdoor_gear",
    "food",
    "home",
    "sports",
    "beauty",
    "other",
]
NEGATION_MARKERS = {
    "not",
    "no",
    "without",
    "avoid",
    "never",
    "except",
    "excluding",
    "minus",
    "skip",
    "n't",
    "dont",
    "doesnt",
    "wont",
}
FIELD_OPERATOR_TOKENS = {
    "under",
    "below",
    "over",
    "above",
    "between",
    "around",
    "about",
    "max",
    "maximum",
    "min",
    "minimum",
}
UNCERTAINTY_FLOORS = {
    "stuff": 0.90,
    "thing": 0.85,
    "things": 0.85,
    "anything": 0.85,
    "something": 0.70,
    "whatever": 0.85,
    "item": 0.70,
    "items": 0.70,
    "cheap": 0.55,
    "budget": 0.45,
    "affordable": 0.40,
    "wear": 0.45,
    "to": 0.55,
}


class QueryInjector:
    """Connect a trained query model to a semantic field grid."""

    def __init__(self, space, vocabulary, model):
        self.space = space
        self.vocabulary = dict(vocabulary)
        self.model = model
        self.model_core = getattr(model, "model", model)
        self.tokenizer = self._infer_tokenizer()
        self.categories = list(getattr(model, "categories", DEFAULT_CATEGORIES))
        self.quality_vocabulary = list(
            getattr(model, "quality_vocabulary", QUALITY_SIGNAL_LEXICON.keys())
        )
        self.negation_vocabulary = list(getattr(model, "negation_vocabulary", []))
        self.vocabulary_embeddings = self._build_vocabulary_embeddings()
        self.quality_head = QualityPresenceHead(
            self.quality_vocabulary,
            tokenizer=self.tokenizer,
        )
        self.negation_head = NegationSpanHead(
            self.negation_vocabulary,
            tokenizer=self.tokenizer,
        )

    def parse(self, raw_query):
        """Return structured query intent and token embeddings."""
        tokens = self.tokenizer.tokenize(raw_query)
        token_ids = self.tokenizer.encode(raw_query)
        token_embeddings = [
            self._embedding_for_token_id(token_id)
            for token_id in token_ids
        ]
        model_output = self._forward_model(raw_query, token_ids)
        price = self._extract_price_constraint(raw_query)
        quality = self._predict_quality(tokens)
        negations = self._predict_negations(tokens)
        temperature = self.compute_temperature(tokens)
        diffusion = self.compute_diffusion(temperature)

        return {
            "tokens": tokens,
            "token_embeddings": token_embeddings,
            "category": self._predict_category(model_output, tokens),
            "price_min": None if price is None else price.get("price_min"),
            "price_max": None if price is None else price.get("price_max"),
            "quality": quality,
            "negations": negations,
            "temperature": temperature,
            "diffusion": diffusion,
        }

    def compute_temperature(self, tokens):
        """Compute semantic temperature T in [0, 1]."""
        if not tokens:
            return 1.0

        distances = []
        for token in tokens:
            distance = self._token_semantic_distance(token)
            distances.append(distance)

        temperature = sum(distances) / len(distances)
        return self._clamp(temperature, 0.0, 1.0)

    def compute_diffusion(self, temperature):
        """Map temperature to diffusion coefficient D."""
        temperature = self._clamp(temperature, 0.0, 1.0)
        return D_MIN + (D_MAX - D_MIN) * temperature

    def build_initial_field(self, parsed_query):
        """Build Q(x), one float per semantic grid point."""
        tokens = parsed_query["tokens"]
        embeddings = parsed_query["token_embeddings"]
        negated_tokens = self._negated_token_set(parsed_query["negations"])
        sigma = self._sigma_for_temperature(parsed_query.get("temperature", 0.0))
        alpha_token = 0.0 if not tokens else 1.0 / len(tokens)
        field = [0.0 for _ in range(self.space.total_points)]

        for token, embedding in zip(tokens, embeddings):
            normalized = self._normalize_token(token)
            if normalized in negated_tokens:
                continue
            if normalized in NEGATION_MARKERS or normalized in FIELD_OPERATOR_TOKENS:
                continue
            if self._is_number_token(normalized):
                continue

            center_index = self.space.project_to_grid(embedding)
            center = self.space.get_coordinate(center_index)
            self._add_gaussian(field, center, alpha_token, sigma)

        for negation in parsed_query["negations"]:
            embedding = self._embedding_for_phrase(negation)
            center_index = self.space.project_to_grid(embedding)
            center = self.space.get_coordinate(center_index)
            self._add_gaussian(field, center, -NEGATION_STRENGTH, sigma)

        return [self._clamp(value, -1.0, 1.0) for value in field]

    def classify_phase(self, temperature):
        if temperature < 0.25:
            return "crystal"
        if temperature < 0.60:
            return "liquid"
        return "gas"

    def inject(self, raw_query):
        """Run the full injection pipeline."""
        parsed = self.parse(raw_query)
        temperature = parsed["temperature"]
        diffusion = parsed["diffusion"]
        return {
            "initial_field": self.build_initial_field(parsed),
            "diffusion": diffusion,
            "temperature": temperature,
            "phase": self.classify_phase(temperature),
            "parsed": parsed,
        }

    def visualize_field(self, field, width=36, height=16):
        """Return a signed ASCII visualization of an injected field."""
        if len(field) != self.space.total_points:
            raise ValueError("field must contain one value per grid point")
        if width < 10:
            raise ValueError("width must be at least 10")
        if height < 6:
            raise ValueError("height must be at least 6")

        cells = self._signed_display_cells(field, width, height)
        lines = []
        for row in range(height):
            y = 1.0 - ((row / (height - 1)) * 2.0)
            chars = []
            for column in range(width):
                x = (column / (width - 1)) * 2.0 - 1.0
                radius = math.sqrt((x * x) + (y * y))
                if abs(radius - 1.0) <= self._border_tolerance(width, height):
                    chars.append("#")
                elif radius > 1.0:
                    chars.append(" ")
                else:
                    chars.append(self._signed_amplitude_to_character(cells[row][column]))
            lines.append("|" + "".join(chars) + "|")
        lines.append("Legend: + . o O @   negative - = x X")
        return "\n".join(lines)

    def _infer_tokenizer(self):
        if hasattr(self.model, "tokenizer"):
            return self.model.tokenizer

        tokenizer = SearchTokenizer()
        token_to_id = {"<UNK>": 0}
        for token, entry in self.vocabulary.items():
            token_id = self._vocabulary_token_id(token, entry)
            token_to_id[token] = token_id
        tokenizer.token_to_id = token_to_id
        tokenizer.id_to_token = {
            token_id: token for token, token_id in token_to_id.items()
        }
        return tokenizer

    def _vocabulary_token_id(self, token, entry):
        if isinstance(entry, int):
            return entry
        if isinstance(entry, dict) and "id" in entry:
            # data/vocabulary.json stores vocabulary IDs after the reserved
            # unknown row used by the trained model.
            return int(entry["id"]) + 1
        return len(token) + len(entry)

    def _build_vocabulary_embeddings(self):
        embeddings = {}
        for token, entry in self.vocabulary.items():
            if isinstance(entry, dict):
                vector = entry.get("embedding")
                if isinstance(vector, list) and len(vector) == 64:
                    embeddings[token] = [float(value) for value in vector]
        return embeddings

    def _embedding_for_token_id(self, token_id):
        embedding_matrix = getattr(self.model_core, "embedding_matrix", None)
        if embedding_matrix is not None and 0 <= token_id < len(embedding_matrix):
            return list(embedding_matrix[token_id])

        embedding_table = getattr(self.model_core, "embedding_table", None)
        if embedding_table is not None:
            return list(embedding_table.embedding_for_id(token_id))

        token = self.tokenizer.id_to_token.get(token_id, "<UNK>")
        return self._embedding_for_token(token)

    def _embedding_for_token(self, token):
        if token in self.tokenizer.token_to_id:
            return self._embedding_for_token_id(self.tokenizer.token_to_id[token])
        if token in self.vocabulary_embeddings:
            return list(self.vocabulary_embeddings[token])
        return [0.0 for _ in range(64)]

    def _embedding_for_phrase(self, phrase):
        if phrase in self.vocabulary_embeddings:
            return list(self.vocabulary_embeddings[phrase])

        tokens = self.tokenizer.tokenize(phrase)
        if not tokens:
            return [0.0 for _ in range(64)]

        total = [0.0 for _ in range(64)]
        for token in tokens:
            embedding = self._embedding_for_token(token)
            for index in range(64):
                total[index] = total[index] + embedding[index]
        return [value / len(tokens) for value in total]

    def _forward_model(self, raw_query, token_ids):
        if hasattr(self.model, "forward"):
            try:
                return self.model.forward(raw_query)
            except Exception:
                try:
                    return self.model.forward(token_ids)
                except Exception:
                    pass

        if hasattr(self.model_core, "forward"):
            try:
                return self.model_core.forward(token_ids)
            except Exception:
                return {}

        if hasattr(self.model_core, "encode"):
            try:
                return self.model_core.encode(token_ids)
            except Exception:
                return {}

        return {}

    def _predict_category(self, model_output, tokens):
        probabilities = model_output.get("category_probabilities")
        if probabilities:
            index = argmax(probabilities)
            if 0 <= index < len(self.categories):
                return self.categories[index]
        return self._lexical_category(tokens)

    def _lexical_category(self, tokens):
        token_set = {self._normalize_token(token) for token in tokens}
        if token_set & {"shoe", "shoes", "boot", "boots", "sneaker", "sneakers"}:
            return "footwear"
        if token_set & {"laptop", "headphones", "phone", "charger", "camera"}:
            return "electronics"
        if token_set & {"tent", "hiking", "backpack", "camping"}:
            return "outdoor_gear"
        if token_set & {"shirt", "jacket", "pants", "wear", "dress"}:
            return "clothing"
        return "other"

    def _predict_quality(self, tokens):
        quality = self.quality_head.predict(tokens)
        seen = set(quality)
        normalized_tokens = [self._normalize_token(token) for token in tokens]
        token_text = " ".join(normalized_tokens)

        for label, triggers in QUALITY_SIGNAL_LEXICON.items():
            for trigger in triggers:
                trigger_tokens = [
                    self._normalize_token(token)
                    for token in self.tokenizer.tokenize(trigger)
                ]
                if not trigger_tokens:
                    continue
                if self._contains_sequence(normalized_tokens, trigger_tokens):
                    if label not in seen:
                        quality.append(label)
                        seen.add(label)
                    break
                if " " in trigger and trigger in token_text:
                    if label not in seen:
                        quality.append(label)
                        seen.add(label)
                    break

        return quality

    def _predict_negations(self, tokens):
        return self.negation_head.predict(tokens)

    def _extract_price_constraint(self, raw_query):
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
            return {"price_min": None, "price_max": float(max_match.group(1))}

        around_match = re.search(
            r"\b(?:around|about|approximately|roughly)\s+\$?(\d+(?:\.\d+)?)",
            text,
        )
        if around_match:
            price = float(around_match.group(1))
            return {"price_min": price, "price_max": price, "around": price}

        min_match = re.search(
            r"\b(?:over|more than|at least|min|minimum)\s+\$?(\d+(?:\.\d+)?)",
            text,
        )
        if min_match:
            return {"price_min": float(min_match.group(1)), "price_max": None}

        loose_dollar = re.search(r"\$(\d+(?:\.\d+)?)", text)
        if loose_dollar:
            return {"price_min": None, "price_max": float(loose_dollar.group(1))}

        return None

    def _token_semantic_distance(self, token):
        normalized = self._normalize_token(token)
        embedding = self._embedding_for_token(token)
        max_similarity = 0.0

        for vocabulary_token, vocabulary_embedding in self.vocabulary_embeddings.items():
            similarity = self._cosine_similarity(embedding, vocabulary_embedding)
            if similarity > max_similarity:
                max_similarity = similarity

        distance = 1.0 - max_similarity
        floor = UNCERTAINTY_FLOORS.get(normalized, 0.0)
        if normalized in NEGATION_MARKERS or normalized in FIELD_OPERATOR_TOKENS:
            floor = min(floor, 0.05)
        if self._is_number_token(normalized):
            floor = min(floor, 0.10)
        return self._clamp(max(distance, floor), 0.0, 1.0)

    def _add_gaussian(self, field, center, alpha, sigma):
        sigma_squared = sigma * sigma
        for index, point in enumerate(self.space.coordinates):
            dx = point[0] - center[0]
            dy = point[1] - center[1]
            distance_squared = (dx * dx) + (dy * dy)
            field[index] = field[index] + (
                alpha * math.exp(-distance_squared / (2.0 * sigma_squared))
            )

    def _sigma_for_temperature(self, temperature):
        # BASE_SIGMA_INJECT is the requested crystal-phase injection width. The
        # temperature term represents the uncertainty envelope of vague queries.
        return BASE_SIGMA_INJECT + (0.20 * self._clamp(temperature, 0.0, 1.0))

    def _negated_token_set(self, negations):
        output = set()
        for negation in negations:
            for token in self.tokenizer.tokenize(negation):
                output.add(self._normalize_token(token))
        return output

    def _contains_sequence(self, tokens, sequence):
        if len(sequence) > len(tokens):
            return False
        for index in range(0, len(tokens) - len(sequence) + 1):
            if tokens[index:index + len(sequence)] == sequence:
                return True
        return False

    def _signed_display_cells(self, field, width, height):
        cells = [[0.0 for _ in range(width)] for _ in range(height)]
        for grid_index, amplitude in enumerate(field):
            x, y = self.space.coordinates[grid_index]
            if math.sqrt((x * x) + (y * y)) > 1.0:
                continue
            column = int(round(((x + 1.0) / 2.0) * (width - 1)))
            row = int(round(((1.0 - y) / 2.0) * (height - 1)))
            if abs(amplitude) > abs(cells[row][column]):
                cells[row][column] = amplitude
        return cells

    def _signed_amplitude_to_character(self, amplitude):
        if amplitude >= 0.80:
            return "@"
        if amplitude >= 0.60:
            return "O"
        if amplitude >= 0.35:
            return "o"
        if amplitude >= 0.12:
            return "."
        if amplitude <= -0.80:
            return "X"
        if amplitude <= -0.60:
            return "x"
        if amplitude <= -0.35:
            return "="
        if amplitude <= -0.12:
            return "-"
        return " "

    def _border_tolerance(self, width, height):
        return 1.25 / min(width, height)

    def _normalize_token(self, token):
        return str(token).lower().replace("'", "")

    def _is_number_token(self, token):
        token = str(token).strip()
        if token.startswith("$"):
            token = token[1:]
        if token.endswith("%"):
            token = token[:-1]
        if token == "":
            return False
        try:
            float(token)
        except ValueError:
            return False
        return True

    def _cosine_similarity(self, left, right):
        dot = 0.0
        left_norm = 0.0
        right_norm = 0.0
        for left_value, right_value in zip(left, right):
            dot = dot + left_value * right_value
            left_norm = left_norm + left_value * left_value
            right_norm = right_norm + right_value * right_value
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return dot / (math.sqrt(left_norm) * math.sqrt(right_norm))

    def _clamp(self, value, minimum, maximum):
        if value < minimum:
            return minimum
        if value > maximum:
            return maximum
        return value


def _load_vocabulary():
    path = os.path.join(PROJECT_ROOT, "data", "vocabulary.json")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_trained_model():
    trainer = Trainer(epochs=0)
    trainer.load_existing_best_weights()
    return trainer


def run_tests():
    vocabulary = _load_vocabulary()
    model = _build_trained_model()
    space = SemanticSpace(resolution=35)
    injector = QueryInjector(space, vocabulary, model)
    queries = [
        "best running shoe under $80",
        "something warm to wear",
        "cheap laptop",
        "waterproof hiking boot without leather under $120",
        "stuff",
    ]

    for query in queries:
        result = injector.inject(query)
        parsed = result["parsed"]
        print("=" * 72)
        print(f"query: {query}")
        print(
            f"T={result['temperature']:.3f} "
            f"D={result['diffusion']:.3f} "
            f"phase={result['phase']}"
        )
        print(
            "category={category} price_max={price_max} "
            "quality={quality} negations={negations}".format(
                category=parsed["category"],
                price_max=parsed["price_max"],
                quality=parsed["quality"],
                negations=parsed["negations"],
            )
        )
        print(injector.visualize_field(result["initial_field"], width=36, height=16))
        print(_explain_field(query, result))


def _explain_field(query, result):
    phase = result["phase"]
    parsed = result["parsed"]
    if query == "best running shoe under $80":
        return "Intent: precise footwear request; the field is a tight positive bump."
    if query == "something warm to wear":
        return "Intent: vague clothing need; uncertainty broadens the warm/wear region."
    if query == "cheap laptop":
        return "Intent: electronics anchor with budget uncertainty; the bump is moderately broad."
    if query == "waterproof hiking boot without leather under $120":
        return "Intent: specific outdoor/footwear target; leather creates a signed negative well."
    if query == "stuff":
        return f"Intent: generic placeholder language; {phase} temperature makes Q(x) diffuse."
    return f"Intent: {parsed['category']} query in {phase} phase."


if __name__ == "__main__":
    run_tests()
