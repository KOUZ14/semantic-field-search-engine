"""Semantic potential landscape.

This module builds the V(x) term in the semantic field equation:

    d(phi) / dt = D * laplacian(phi) - lambda * V(x) * phi

The potential exists before a query arrives. Vocabulary concepts carve
attractive wells into a 2D semantic space, and query meaning can then move
toward the nearest dense region.

Only the Python standard library is used.
"""

import json
import math
import os

try:
    from engine.space import SemanticSpace
except ModuleNotFoundError:
    from space import SemanticSpace


class SemanticPotential:
    """Potential landscape induced by known vocabulary concepts."""

    def __init__(self, space, vocabulary):
        """Store the semantic space and raw vocabulary.

        Parameters:
        - space: SemanticSpace instance from engine/space.py
        - vocabulary: mapping word -> {"embedding": 64 floats, "frequency": int}
        """
        self.space = space
        self.vocabulary = vocabulary

        # Public well list requested by the assignment:
        #     [(grid_index, alpha, sigma), ...]
        # Parallel metadata keeps the public tuple compact while still allowing
        # nearest_concept() and visualization labels to recover vocabulary words.
        self.wells = []
        self.well_words = []
        self.well_coordinates = []
        self.well_orders = []

        self.landscape = None
        self.gradient = None

    def build_wells(self):
        """Project vocabulary entries into the grid and assign well parameters."""
        self.wells = []
        self.well_words = []
        self.well_coordinates = []
        self.well_orders = []
        self.landscape = None
        self.gradient = None

        max_frequency = self._max_frequency()

        for fallback_order, word in enumerate(sorted(self.vocabulary)):
            entry = self.vocabulary[word]
            embedding = entry.get("embedding")
            frequency = int(entry.get("frequency", 0))
            vocabulary_order = int(entry.get("id", fallback_order))

            if not isinstance(embedding, list) or len(embedding) != 64:
                raise ValueError(f"vocabulary entry {word!r} must have a 64-float embedding")

            grid_index = self.space.project_to_grid(embedding)

            # Strength derivation:
            # - Raw frequency is heavy-tailed, so log(1 + f) compresses large
            #   counts while keeping zero at zero.
            # - Dividing by log(1 + max_frequency) maps the strongest known
            #   concept to 1.0 and all other concepts into [0, 1].
            if max_frequency <= 0:
                alpha = 0.0
            else:
                alpha = math.log(1.0 + frequency) / math.log(1.0 + max_frequency)

            sigma = self._sigma_for_word(word, frequency)
            coordinate = self.space.get_coordinate(grid_index)

            self.wells.append((grid_index, alpha, sigma))
            self.well_words.append(word)
            self.well_coordinates.append(coordinate)
            self.well_orders.append(vocabulary_order)

        return self.wells

    def compute_landscape(self):
        """Evaluate V(x) at every grid point.

        Formula derivation:
        1. A concept centered at mu contributes a Gaussian bump:
              exp(-||x - mu||^2 / (2 * sigma^2))
           The value is 1 at the center and decays smoothly with distance.
        2. Multiplying by alpha gives common concepts deeper influence.
        3. The potential is negative because known meanings are attractive
           wells, so denser semantic regions have lower V:
              V(x) = -sum(alpha_c * exp(-d(x, mu_c)^2 / (2 * sigma_c^2)))
        """
        if not self.wells:
            self.build_wells()

        landscape = []

        for point in self.space.coordinates:
            px, py = point
            value = 0.0

            for well_index, well in enumerate(self.wells):
                _, alpha, sigma = well

                if alpha == 0.0:
                    continue

                mux, muy = self.well_coordinates[well_index]
                dx = px - mux
                dy = py - muy
                distance_squared = (dx * dx) + (dy * dy)
                sigma_squared = sigma * sigma

                exponent = -distance_squared / (2.0 * sigma_squared)
                value -= alpha * math.exp(exponent)

            landscape.append(value)

        self.landscape = landscape
        return landscape

    def compute_gradient(self):
        """Compute the gradient of V at every grid point.

        Formula derivation for one concept:
            V_c(x) = -alpha * exp(-||x - mu||^2 / (2 * sigma^2))

        The x derivative of the exponent is:
            d/dx[-(x - mu_x)^2 / (2 * sigma^2)]
              = -(x - mu_x) / sigma^2

        Chain rule:
            dV_c/dx = -alpha * exp(exponent) * (-(x - mu_x) / sigma^2)
                    = alpha * ((x - mu_x) / sigma^2) * exp(exponent)

        The y derivative is the same with y coordinates.

        Physical meaning:
        - gradient = (dV/dx, dV/dy) points uphill, toward increasing potential.
        - Meaning falls downhill into wells along -gradient. That downhill
          direction is where an unconstrained query would be pulled.
        """
        if not self.wells:
            self.build_wells()

        gradient = []

        for point in self.space.coordinates:
            px, py = point
            gx = 0.0
            gy = 0.0

            for well_index, well in enumerate(self.wells):
                _, alpha, sigma = well

                if alpha == 0.0:
                    continue

                mux, muy = self.well_coordinates[well_index]
                dx = px - mux
                dy = py - muy
                distance_squared = (dx * dx) + (dy * dy)
                sigma_squared = sigma * sigma

                exponent = -distance_squared / (2.0 * sigma_squared)
                gaussian = math.exp(exponent)

                gx += alpha * (dx / sigma_squared) * gaussian
                gy += alpha * (dy / sigma_squared) * gaussian

            gradient.append((gx, gy))

        self.gradient = gradient
        return gradient

    def get_well_depth(self, grid_index):
        """Return V(x) at a grid point. More negative means more meaning-dense."""
        self.space._validate_grid_index(grid_index)

        if self.landscape is None:
            self.compute_landscape()

        return self.landscape[grid_index]

    def nearest_concept(self, grid_index, top_k=3):
        """Return the nearest vocabulary well centers to a grid point."""
        self.space._validate_grid_index(grid_index)

        if top_k < 1:
            return []

        if not self.wells:
            self.build_wells()

        origin = self.space.get_coordinate(grid_index)
        distances = []

        for well_index, word in enumerate(self.well_words):
            center = self.well_coordinates[well_index]
            distance = self.space.euclidean_distance(origin, center)
            distances.append((word, distance, self.well_orders[well_index]))

        distances.sort(key=lambda item: (item[1], item[2], item[0]))
        return [
            (word, distance)
            for word, distance, _ in distances[:top_k]
        ]

    def visualize_landscape(self, width=40, height=20):
        """Return an ASCII visualization of the potential landscape.

        The SemanticSpace visualizer expects nonnegative amplitudes where larger
        values are drawn with denser characters. Because wells are negative, this
        method maps depth = -V(x) into [0, 1] before passing it to the visualizer.
        Deeper wells therefore appear as darker/heavier characters.
        """
        if self.landscape is None:
            self.compute_landscape()

        depths = [-value for value in self.landscape]
        max_depth = max(depths) if depths else 0.0

        if max_depth <= 0.0:
            field = [0.0 for _ in depths]
        else:
            field = [depth / max_depth for depth in depths]

        drawing = self.space.visualize(field=field, width=width, height=height)
        labels = self._deepest_label_lines(5)

        if labels:
            return drawing + "\n\nDeepest wells:\n" + "\n".join(labels)

        return drawing

    def _max_frequency(self):
        """Return the maximum nonnegative frequency in the vocabulary."""
        max_frequency = 0

        for entry in self.vocabulary.values():
            frequency = int(entry.get("frequency", 0))

            if frequency > max_frequency:
                max_frequency = frequency

        return max_frequency

    def _sigma_for_word(self, word, frequency):
        """Choose a Gaussian width from token shape and observed frequency."""
        if len(word) == 1 or self._is_number_token(word):
            return 0.05

        if frequency <= 2:
            return 0.08

        if frequency < 10:
            return 0.15

        return 0.25

    def _is_number_token(self, word):
        """Return True for plain, priced, or percent-style numeric tokens."""
        token = word.strip()

        if token.startswith("$"):
            token = token[1:]

        if token.endswith("%"):
            token = token[:-1]

        token = token.replace(",", "")

        if token == "":
            return False

        try:
            float(token)
        except ValueError:
            return False

        return True

    def _deepest_label_lines(self, count):
        """Describe the deepest grid points and their nearest vocabulary words."""
        if self.landscape is None:
            return []

        deepest = sorted(
            enumerate(self.landscape),
            key=lambda item: (item[1], item[0])
        )[:count]

        lines = []

        for rank, item in enumerate(deepest, start=1):
            grid_index, value = item
            coordinate = self.space.get_coordinate(grid_index)
            nearest = self.nearest_concept(grid_index, top_k=1)
            word = nearest[0][0] if nearest else "<none>"

            lines.append(
                f"{rank}. {word} at grid {grid_index} "
                f"({coordinate[0]:.3f}, {coordinate[1]:.3f}) V={value:.6f}"
            )

        return lines


def _load_vocabulary():
    """Load data/vocabulary.json relative to the repository root."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "data", "vocabulary.json")

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _nearest_grid_index(space, coordinate):
    """Return the nearest grid index to a normalized 2D coordinate."""
    best_index = 0
    best_distance = None

    for grid_index, grid_coordinate in enumerate(space.coordinates):
        distance = space.euclidean_distance(coordinate, grid_coordinate)

        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_index = grid_index

    return best_index


def run_tests():
    """Run the requested smoke tests and demonstration."""
    print("a. Load vocabulary from data/vocabulary.json")
    vocabulary = _load_vocabulary()
    print(f"Vocabulary entries: {len(vocabulary)}")
    print()

    space = SemanticSpace(resolution=51)
    potential = SemanticPotential(space, vocabulary)

    print("b. Build wells")
    wells = potential.build_wells()
    print(f"Total well count: {len(wells)}")
    print()

    print("c. Compute landscape")
    landscape = potential.compute_landscape()
    minimum = min(landscape)
    maximum = max(landscape)
    mean = sum(landscape) / len(landscape)
    print(f"min V:  {minimum:.6f}")
    print(f"max V:  {maximum:.6f}")
    print(f"mean V: {mean:.6f}")
    print()

    print("d. Five deepest points and nearest concepts")
    deepest = sorted(
        enumerate(landscape),
        key=lambda item: (item[1], item[0])
    )[:5]

    for rank, item in enumerate(deepest, start=1):
        grid_index, value = item
        coordinate = space.get_coordinate(grid_index)
        concepts = potential.nearest_concept(grid_index, top_k=3)
        concept_text = ", ".join(
            f"{word} ({distance:.3f})"
            for word, distance in concepts
        )
        print(
            f"{rank}. grid {grid_index} "
            f"({coordinate[0]:.3f}, {coordinate[1]:.3f}) "
            f"V={value:.6f}: {concept_text}"
        )

    print()

    print("e. Full landscape visualization")
    print(potential.visualize_landscape(width=40, height=20))
    print()

    print("f. Gradient at center point (0, 0)")
    gradient = potential.compute_gradient()
    center_index = _nearest_grid_index(space, (0.0, 0.0))
    center_coordinate = space.get_coordinate(center_index)
    gx, gy = gradient[center_index]
    print(
        f"center grid {center_index} "
        f"({center_coordinate[0]:.3f}, {center_coordinate[1]:.3f}) "
        f"gradient=({gx:.6f}, {gy:.6f})"
    )
    print("For a symmetric vocabulary field this would be near (0, 0).")
    print("Meaning flows downhill in the opposite direction: (-dV/dx, -dV/dy).")
    print()

    print('g. nearest_concept for a grid point near where "shoe" projects')
    if "shoe" in vocabulary:
        shoe_index = space.project_to_grid(vocabulary["shoe"]["embedding"])
        shoe_coordinate = space.get_coordinate(shoe_index)
        print(
            f'"shoe" projects near grid {shoe_index} '
            f"({shoe_coordinate[0]:.3f}, {shoe_coordinate[1]:.3f})"
        )
        for word, distance in potential.nearest_concept(shoe_index, top_k=5):
            print(f"{word}: distance {distance:.6f}")
    else:
        print('"shoe" is not present in data/vocabulary.json')


if __name__ == "__main__":
    run_tests()
