"""Readout layer for settled semantic fields.

The solver produces a settled field phi*(x). This module interprets that field:
it detects answer peaks, measures how concentrated the result is, scores
products against the bright field regions, and formats the ranked results.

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


class FieldReadout:
    """Extract products and presentation decisions from a settled field."""

    def __init__(self, space, potential):
        self.space = space
        self.potential = potential
        self.total_points = space.total_points

    def find_peaks(self, field, min_amplitude=0.3):
        """Return local field maxima above ``min_amplitude``.

        A point is a peak when it is strictly brighter than every neighboring
        point. Neighbor lookup follows the SemanticSpace API when available.
        """
        self._validate_field(field)

        peaks = []

        for grid_index, amplitude in enumerate(field):
            if amplitude <= min_amplitude:
                continue

            neighbor_indices = self._neighbor_indices(grid_index)

            if all(amplitude > field[neighbor_index] for neighbor_index in neighbor_indices):
                coordinate = self.space.get_coordinate(grid_index)
                peaks.append({
                    "grid_index": grid_index,
                    "coordinate": coordinate,
                    "amplitude": amplitude,
                    "width": self._peak_width(field, grid_index, radius=0.3),
                    "nearest_concepts": self.potential.nearest_concept(grid_index, top_k=3),
                })

        peaks.sort(key=lambda peak: peak["amplitude"], reverse=True)
        return peaks

    def compute_psi(self, field):
        """Compute the order parameter Psi in [0, 1]."""
        self._validate_field(field)

        masses = [max(value, 0.0) for value in field]
        total_mass = sum(masses)

        if total_mass <= 0.0:
            return 0.0

        if self.total_points <= 1:
            return 1.0

        epsilon = 1e-12
        entropy = 0.0

        for mass in masses:
            if mass <= 0.0:
                continue
            probability = mass / total_mass
            entropy -= probability * math.log(probability + epsilon)

        psi = 1.0 - (entropy / math.log(self.total_points))
        return self._clamp(psi, 0.0, 1.0)

    def classify_result_phase(self, psi):
        """Classify result clarity from the settled-field order parameter."""
        if psi < 0.3:
            return "gas"
        if psi < 0.65:
            return "liquid"
        return "crystal"

    def score_products(self, field, products, parsed_query):
        """Score products by field brightness plus hard constraints and bonuses."""
        self._validate_field(field)

        ranked = []
        price_max = parsed_query.get("price_max")
        negations = list(parsed_query.get("negations") or [])
        quality_signals = list(parsed_query.get("quality") or [])

        for product in products:
            grid_index = self.space.project_to_grid(product["embedding"])
            coordinate = self.space.get_coordinate(grid_index)
            base_score = field[grid_index]
            score = base_score

            breakdown = {
                "grid_index": grid_index,
                "coordinate": coordinate,
                "base_score": base_score,
                "price_constraint": {
                    "price_max": price_max,
                    "product_price": product.get("price"),
                    "passed": True,
                    "decision": "no maximum price constraint",
                },
                "negation_filters": [],
                "quality_bonuses": [],
                "final_score": None,
                "decisions": [
                    "Base score is field[{index}] = {score:.6f}.".format(
                        index=grid_index,
                        score=base_score,
                    )
                ],
            }

            if price_max is not None:
                product_price = float(product.get("price", 0.0))
                passed = product_price <= float(price_max)
                breakdown["price_constraint"] = {
                    "price_max": float(price_max),
                    "product_price": product_price,
                    "passed": passed,
                    "decision": (
                        "passed: {price:.2f} <= {limit:.2f}"
                        if passed
                        else "failed: {price:.2f} > {limit:.2f}; score set to 0.0"
                    ).format(price=product_price, limit=float(price_max)),
                }
                breakdown["decisions"].append(
                    "Price constraint {decision}.".format(
                        decision=breakdown["price_constraint"]["decision"]
                    )
                )
                if not passed:
                    score = 0.0

            for negated_concept in negations:
                matched = self._concept_matches_product(negated_concept, product)
                decision = {
                    "concept": negated_concept,
                    "matched": matched,
                    "decision": (
                        "matched product text; score multiplied by 0.0"
                        if matched
                        else "not present in product name or attributes"
                    ),
                }
                breakdown["negation_filters"].append(decision)
                breakdown["decisions"].append(
                    "Negation {concept!r}: {decision}.".format(
                        concept=negated_concept,
                        decision=decision["decision"],
                    )
                )
                if matched:
                    score *= 0.0

            if not negations:
                breakdown["decisions"].append("No negated concepts to filter.")

            for quality_signal in quality_signals:
                matched = self._quality_matches_attributes(quality_signal, product)
                decision = {
                    "signal": quality_signal,
                    "matched": matched,
                    "multiplier": 1.2 if matched else 1.0,
                    "decision": (
                        "matched product attributes; score multiplied by 1.2"
                        if matched
                        else "not present in product attributes"
                    ),
                }
                breakdown["quality_bonuses"].append(decision)
                breakdown["decisions"].append(
                    "Quality {signal!r}: {decision}.".format(
                        signal=quality_signal,
                        decision=decision["decision"],
                    )
                )
                if matched:
                    score *= 1.2

            if not quality_signals:
                breakdown["decisions"].append("No quality signals to boost.")

            breakdown["final_score"] = score

            result = dict(product)
            result["score"] = score
            result["score_breakdown"] = breakdown
            ranked.append(result)

        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked

    def format_results(self, ranked_products, phase, peaks):
        """Format ranked products according to gas/liquid/crystal phase."""
        if not ranked_products:
            return "No matching products found."

        reference_score = max(
            (product.get("score", 0.0) for product in ranked_products),
            default=0.0,
        )

        if phase == "crystal":
            product = ranked_products[0]
            return "\n".join([
                "▶ {name} — ${price:.2f}".format(
                    name=product["name"],
                    price=float(product["price"]),
                ),
                "   Match: {match}% | Category: {category}".format(
                    match=self._match_percent(product["score"], reference_score),
                    category=product["category"],
                ),
                "   Why: {why}".format(why=self._why_text(product, peaks)),
            ])

        if phase == "liquid":
            lines = ["Top 3 matches:"]
            for rank, product in enumerate(ranked_products[:3], start=1):
                lines.append(
                    " {rank}. {name} — ${price:.2f} — Match: {match}%".format(
                        rank=rank,
                        name=product["name"],
                        price=float(product["price"]),
                        match=self._match_percent(product["score"], reference_score),
                    )
                )
            return "\n".join(lines)

        category_counts = {}
        for product in ranked_products:
            if product.get("score", 0.0) <= 0.0:
                continue
            category = product.get("category", "other")
            category_counts[category] = category_counts.get(category, 0) + 1

        if not category_counts:
            return "No matching products remain after constraints."

        lines = ["Your search covers several areas:"]
        for category, count in sorted(
            category_counts.items(),
            key=lambda item: (-item[1], item[0]),
        ):
            lines.append(" · {category} ({count} products)".format(
                category=self._category_label(category),
                count=count,
            ))
        lines.append("Refine your search or browse these categories.")
        return "\n".join(lines)

    def _validate_field(self, field):
        if len(field) != self.total_points:
            raise ValueError("field must contain one value per grid point")

    def _neighbor_indices(self, grid_index):
        if hasattr(self.space, "get_neighbors"):
            return [
                index
                for index in self.space.get_neighbors(grid_index)
                if index != grid_index
            ]

        resolution = self.space.resolution
        row = grid_index // resolution
        column = grid_index % resolution
        neighbors = []
        if row > 0:
            neighbors.append(grid_index - resolution)
        if row < resolution - 1:
            neighbors.append(grid_index + resolution)
        if column > 0:
            neighbors.append(grid_index - 1)
        if column < resolution - 1:
            neighbors.append(grid_index + 1)
        return neighbors

    def _peak_width(self, field, peak_index, radius):
        peak_coordinate = self.space.get_coordinate(peak_index)
        numerator = 0.0
        denominator = 0.0

        for grid_index, value in enumerate(field):
            if value <= 0.0:
                continue

            coordinate = self.space.get_coordinate(grid_index)
            distance = self.space.euclidean_distance(peak_coordinate, coordinate)

            if distance <= radius:
                numerator += (distance * distance) * value
                denominator += value

        if denominator <= 0.0:
            return 0.0

        return math.sqrt(numerator / denominator)

    def _concept_matches_product(self, concept, product):
        concept_text = self._normalize_text(concept)
        if not concept_text:
            return False

        searchable = self._product_search_text(product)
        return concept_text in searchable

    def _quality_matches_attributes(self, quality_signal, product):
        signal = self._normalize_text(quality_signal)
        if not signal:
            return False

        for attribute in product.get("attributes", []):
            attribute_text = self._normalize_text(attribute)
            if signal in attribute_text or attribute_text in signal:
                return True

        return False

    def _product_search_text(self, product):
        parts = [product.get("name", "")]
        parts.extend(product.get("attributes", []))
        return self._normalize_text(" ".join(parts))

    def _normalize_text(self, value):
        text = str(value).lower()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return " ".join(text.split())

    def _match_percent(self, score, reference_score):
        if reference_score <= 0.0:
            return 0
        return int(round(self._clamp(score / reference_score, 0.0, 1.0) * 100.0))

    def _why_text(self, product, peaks):
        breakdown = product.get("score_breakdown", {})
        phrases = []

        if self._near_peak(breakdown.get("grid_index"), peaks):
            phrases.append("field peak at this location")
        else:
            phrases.append("bright settled field at this location")

        price_constraint = breakdown.get("price_constraint", {})
        if price_constraint.get("passed"):
            phrases.append("price constraint passed")

        matched_quality = [
            item["signal"]
            for item in breakdown.get("quality_bonuses", [])
            if item.get("matched")
        ]
        if matched_quality:
            phrases.append("quality signals matched: " + ", ".join(matched_quality))
        else:
            phrases.append("no requested quality attributes matched")

        return "; ".join(phrases)

    def _near_peak(self, grid_index, peaks):
        if grid_index is None:
            return False
        if not peaks:
            return False

        coordinate = self.space.get_coordinate(grid_index)
        for peak in peaks[:3]:
            peak_coordinate = peak["coordinate"]
            if self.space.euclidean_distance(coordinate, peak_coordinate) <= 0.3:
                return True
        return False

    def _category_label(self, category):
        return str(category).replace("_", " ").capitalize()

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
    from model.trainer import Trainer

    trainer = Trainer(epochs=0)
    trainer.load_existing_best_weights()
    return trainer


def _average_embedding(vocabulary, terms):
    vectors = []

    for term in terms:
        for token in re.findall(r"[a-z0-9]+", term.lower()):
            entry = vocabulary.get(token)
            if entry and isinstance(entry.get("embedding"), list):
                vectors.append(entry["embedding"])

    if not vectors:
        return [0.0 for _ in range(64)]

    return [
        sum(vector[dimension] for vector in vectors) / len(vectors)
        for dimension in range(64)
    ]


def _product(name, price, category, attributes, vocabulary):
    embedding_terms = [name, category]
    embedding_terms.extend(attributes)
    return {
        "name": name,
        "price": price,
        "category": category,
        "attributes": attributes,
        "embedding": _average_embedding(vocabulary, embedding_terms),
    }


def _test_products(vocabulary):
    return [
        _product(
            "Brooks Ghost 15",
            79.99,
            "footwear",
            ["running", "neutral", "cushioned"],
            vocabulary,
        ),
        _product(
            "Nike Air Zoom",
            110.00,
            "footwear",
            ["running", "responsive"],
            vocabulary,
        ),
        _product(
            "Adidas Ultraboost",
            180.00,
            "footwear",
            ["running", "premium"],
            vocabulary,
        ),
        _product(
            "Asics Gel Nimbus",
            75.00,
            "footwear",
            ["running", "stability", "cushioned"],
            vocabulary,
        ),
        _product(
            "New Balance Fresh Foam",
            69.99,
            "footwear",
            ["running", "comfortable", "wide fit"],
            vocabulary,
        ),
        _product(
            "Hoka Clifton 9",
            130.00,
            "footwear",
            ["running", "maximal cushion"],
            vocabulary,
        ),
        _product(
            "North Face Hiking Boot",
            89.99,
            "outdoor_gear",
            ["hiking", "waterproof", "durable"],
            vocabulary,
        ),
        _product(
            "Sony WH-1000XM5",
            349.00,
            "electronics",
            ["headphones", "noise cancelling"],
            vocabulary,
        ),
        _product(
            "Saucony Ride 16",
            74.99,
            "footwear",
            ["running", "versatile", "cushioned"],
            vocabulary,
        ),
        _product(
            "On Cloudrunner",
            139.99,
            "footwear",
            ["running", "lightweight"],
            vocabulary,
        ),
    ]


def _print_score_breakdowns(ranked_products):
    print("Full score breakdowns:")
    for product in ranked_products:
        breakdown = product["score_breakdown"]
        coordinate = breakdown["coordinate"]
        print()
        print("{name}: final_score={score:.6f}".format(
            name=product["name"],
            score=product["score"],
        ))
        print("  grid_index={index} coordinate=({x:.3f}, {y:.3f})".format(
            index=breakdown["grid_index"],
            x=coordinate[0],
            y=coordinate[1],
        ))
        print("  base_score={score:.6f}".format(score=breakdown["base_score"]))
        print("  price: {decision}".format(
            decision=breakdown["price_constraint"]["decision"]
        ))

        for decision in breakdown["negation_filters"]:
            print("  negation {concept!r}: {text}".format(
                concept=decision["concept"],
                text=decision["decision"],
            ))

        if not breakdown["negation_filters"]:
            print("  negation: none")

        for decision in breakdown["quality_bonuses"]:
            print("  quality {signal!r}: {text}".format(
                signal=decision["signal"],
                text=decision["decision"],
            ))

        if not breakdown["quality_bonuses"]:
            print("  quality: none")

        print("  decisions:")
        for decision in breakdown["decisions"]:
            print("    - " + decision)


def run_tests():
    """Run a file-local readout demonstration using the solver query test."""
    from engine.injector import QueryInjector
    from engine.potential import SemanticPotential
    from engine.solver import FieldSolver
    from engine.space import SemanticSpace

    vocabulary = _load_vocabulary()
    space = SemanticSpace(resolution=51)
    potential = SemanticPotential(space, vocabulary)
    potential.compute_landscape()

    solver = FieldSolver(space, potential, lambda_coupling=2.0)
    model = _build_trained_model()
    injector = QueryInjector(space, vocabulary, model)

    injection = injector.inject("best running shoe under $80")
    delta_t, epsilon, max_iterations = solver.get_phase_params(injection["phase"])
    result = solver.solve(
        injection["initial_field"],
        injection["diffusion"],
        max_iterations=max_iterations,
        epsilon=epsilon,
        delta_t=delta_t,
    )

    readout = FieldReadout(space, potential)
    field = result["field"]
    peaks = readout.find_peaks(field)
    psi = readout.compute_psi(field)
    phase = readout.classify_result_phase(psi)
    ranked = readout.score_products(field, _test_products(vocabulary), injection["parsed"])

    expected_zero = {
        "Nike Air Zoom",
        "Adidas Ultraboost",
        "Hoka Clifton 9",
        "North Face Hiking Boot",
        "On Cloudrunner",
    }
    scores_by_name = {product["name"]: product["score"] for product in ranked}
    for name in expected_zero:
        assert scores_by_name[name] == 0.0, name

    print('Readout for "best running shoe under $80"')
    print("solver_phase={phase} psi={psi:.3f} readout_phase={readout_phase}".format(
        phase=injection["phase"],
        psi=psi,
        readout_phase=phase,
    ))
    print("peaks_found={count}".format(count=len(peaks)))
    for peak in peaks[:5]:
        concepts = ", ".join(word for word, _ in peak["nearest_concepts"])
        print(
            "  peak grid={grid} amplitude={amplitude:.3f} width={width:.3f} concepts={concepts}".format(
                grid=peak["grid_index"],
                amplitude=peak["amplitude"],
                width=peak["width"],
                concepts=concepts,
            )
        )

    print()
    print("Crystal phase formatted output:")
    print(readout.format_results(ranked, "crystal", peaks))
    print()
    _print_score_breakdowns(ranked)


if __name__ == "__main__":
    run_tests()
