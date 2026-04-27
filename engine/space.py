"""Semantic space grid and distance geometry.

This module builds the geometric foundation for a semantic field search engine.
The research idea is continuous: meanings live in a smooth space. Computation is
discrete: this class samples that space into a finite 2D grid.

Only the Python standard library is used.
"""

import math
import random


class SemanticSpace:
    """Discretized 2D semantic space with Poincare disk geometry."""

    def __init__(self, resolution=50):
        """Create a square grid and store normalized coordinates.

        Design decision: require at least two points per axis. The normalization
        formula divides by ``resolution - 1`` so resolution 1 cannot represent a
        span from -1 to 1.
        """
        if resolution < 2:
            raise ValueError("resolution must be at least 2")

        self.resolution = resolution

        # The flat index is row-major: index = i * resolution + j.
        # Keeping the integer grid points is useful for debugging and for
        # converting between list indices and 2D grid positions.
        self.points = [
            (i, j)
            for i in range(resolution)
            for j in range(resolution)
        ]

        self.total_points = len(self.points)

        # The canonical representation is continuous coordinates in [-1, 1].
        # This gives every algorithm the same coordinate system regardless of
        # grid resolution.
        self.coordinates = []

        for i, j in self.points:
            x = self._normalize_grid_coordinate(i)
            y = self._normalize_grid_coordinate(j)
            self.coordinates.append((x, y))

    def _normalize_grid_coordinate(self, coord):
        """Map one integer grid coordinate into the range [-1, 1]."""
        return (coord / (self.resolution - 1)) * 2.0 - 1.0

    def _clamp_inside_disk(self, point):
        """Clamp a 2D point radially so it stays inside the Poincare disk.

        The Poincare disk metric is defined only for points with norm < 1. Grid
        coordinates are sampled from the square [-1, 1] x [-1, 1], so corners and
        some edge points lie outside the disk. Radial clamping keeps direction
        intact while moving invalid points just inside the boundary.
        """
        x, y = point
        norm = math.sqrt((x * x) + (y * y))

        if norm >= 1.0:
            scale = 0.999 / norm
            return (x * scale, y * scale)

        return (x, y)

    def poincare_distance(self, x, y):
        """Return hyperbolic distance between two normalized 2D coordinates.

        Formula derivation:
        1. Euclidean squared separation is ||x - y||^2.
        2. In the Poincare disk, distances are scaled by each point's remaining
           room to the boundary: (1 - ||x||^2)(1 - ||y||^2).
        3. The disk distance is:

              arccosh(1 + 2 * ||x - y||^2
                            / ((1 - ||x||^2)(1 - ||y||^2)))

        The denominator shrinks as either point moves toward norm 1. That makes
        distance grow faster near the boundary than it does near the center.
        Semantically, this is useful because broad/general concepts can live
        near the center where many neighbors remain close, while narrow/specific
        concepts can live near the boundary where small Euclidean moves create
        larger semantic separation.
        """
        x = self._clamp_inside_disk(x)
        y = self._clamp_inside_disk(y)

        x0, x1 = x
        y0, y1 = y

        difference_0 = x0 - y0
        difference_1 = x1 - y1

        squared_difference = (
            (difference_0 * difference_0)
            + (difference_1 * difference_1)
        )

        x_norm_squared = (x0 * x0) + (x1 * x1)
        y_norm_squared = (y0 * y0) + (y1 * y1)

        denominator = (
            (1.0 - x_norm_squared)
            * (1.0 - y_norm_squared)
        )

        # After radial clamping the denominator should be positive. This guard
        # protects the formula from tiny floating-point underflow at the edge.
        if denominator <= 0.0:
            denominator = 1e-12

        delta = (2.0 * squared_difference) / denominator

        # The true formula cannot produce a negative delta. Very small negative
        # values can only come from floating-point precision, so clamp them.
        if delta < 0.0:
            delta = 0.0

        return math.acosh(1.0 + delta)

    def euclidean_distance(self, x, y):
        """Return standard L2 distance between two 2D coordinates."""
        difference_0 = x[0] - y[0]
        difference_1 = x[1] - y[1]

        return math.sqrt(
            (difference_0 * difference_0)
            + (difference_1 * difference_1)
        )

    def get_neighbors(self, grid_index, epsilon=0.15):
        """Return flat grid indices within hyperbolic distance epsilon.

        Design decision: this intentionally performs a full scan. For the
        current teaching-scale grid, O(resolution^2) is simple and correct. A
        later engine can add a spatial index without changing the public method.
        """
        self._validate_grid_index(grid_index)

        origin = self.coordinates[grid_index]
        neighbors = []

        for candidate_index, candidate in enumerate(self.coordinates):
            distance = self.poincare_distance(origin, candidate)

            if distance <= epsilon:
                neighbors.append(candidate_index)

        return neighbors

    def _embedding_to_coordinate(self, embedding_vector):
        """Project a 64D embedding into a 2D coordinate inside the disk.

        This is not true PCA. It is a deterministic PCA-like compression:
        - component 1 is the sum of dimensions 0..31
        - component 2 is the sum of dimensions 32..63

        Design decision: divide by the sum of absolute values in each half.
        That keeps each component in [-1, 1] when the source values have mixed
        signs, avoids one large half dominating the scale, and handles zero
        vectors without division errors.
        """
        if len(embedding_vector) != 64:
            raise ValueError("embedding_vector must contain exactly 64 values")

        first_half = embedding_vector[:32]
        second_half = embedding_vector[32:]

        first_sum = sum(first_half)
        second_sum = sum(second_half)

        first_scale = sum(abs(value) for value in first_half)
        second_scale = sum(abs(value) for value in second_half)

        if first_scale == 0.0:
            component_1 = 0.0
        else:
            component_1 = first_sum / first_scale

        if second_scale == 0.0:
            component_2 = 0.0
        else:
            component_2 = second_sum / second_scale

        # Keep projected embeddings away from norm 1, where hyperbolic distance
        # approaches infinity. The requested range is [-0.95, 0.95] per axis.
        x = self._clamp_scalar(component_1, -0.95, 0.95)
        y = self._clamp_scalar(component_2, -0.95, 0.95)

        # The square clamp above can still produce a point outside the disk, for
        # example (0.95, 0.95). Apply radial clamping to preserve the Poincare
        # disk invariant while staying within the requested scalar range.
        return self._clamp_to_radius((x, y), 0.95)

    def _clamp_scalar(self, value, minimum, maximum):
        """Clamp one scalar into an inclusive range."""
        if value < minimum:
            return minimum

        if value > maximum:
            return maximum

        return value

    def _clamp_to_radius(self, point, radius):
        """Clamp a 2D point to a maximum Euclidean radius."""
        x, y = point
        norm = math.sqrt((x * x) + (y * y))

        if norm > radius:
            scale = radius / norm
            return (x * scale, y * scale)

        return point

    def project_to_grid(self, embedding_vector):
        """Project a 64D embedding vector to the nearest flat grid index."""
        projected = self._embedding_to_coordinate(embedding_vector)

        best_index = 0
        best_distance = None

        for grid_index, coordinate in enumerate(self.coordinates):
            distance = self.euclidean_distance(projected, coordinate)

            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index = grid_index

        return best_index

    def get_coordinate(self, grid_index):
        """Return the normalized 2D coordinate for a flat grid index."""
        self._validate_grid_index(grid_index)

        return self.coordinates[grid_index]

    def _validate_grid_index(self, grid_index):
        """Raise a clear error for invalid flat grid indices."""
        if grid_index < 0 or grid_index >= self.total_points:
            raise IndexError("grid_index out of range")

    def visualize(self, field=None, width=40, height=20):
        """Return an ASCII visualization of the Poincare disk.

        If ``field`` is omitted, the drawing shows only the disk boundary. If a
        field is provided, grid amplitudes are max-pooled into display cells and
        converted to characters.

        Design decision: return the drawing string and also let callers print it
        themselves. Returning is easier to test and compose than printing inside
        the method.
        """
        if width < 10:
            raise ValueError("width must be at least 10")

        if height < 6:
            raise ValueError("height must be at least 6")

        if field is not None and len(field) != self.total_points:
            raise ValueError("field must contain one value per grid point")

        lines = []
        lines.append("Semantic Space (Poincare disk)")
        lines.append("x scale: -1.0 left, 0 center, +1.0 right")
        lines.append("y scale: +1.0 top, 0 center, -1.0 bottom")
        lines.append("")

        display_field = None

        if field is not None:
            display_field = self._field_to_display_cells(field, width, height)

        for row in range(height):
            characters = []

            y = 1.0 - ((row / (height - 1)) * 2.0)

            for column in range(width):
                x = (column / (width - 1)) * 2.0 - 1.0
                radius = math.sqrt((x * x) + (y * y))

                if abs(radius - 1.0) <= self._border_tolerance(width, height):
                    characters.append("#")
                elif radius > 1.0:
                    characters.append(" ")
                elif display_field is None:
                    characters.append(" ")
                else:
                    characters.append(self._amplitude_to_character(display_field[row][column]))

            lines.append("|" + "".join(characters) + "|")

        lines.append("")
        lines.append("      -1.0" + (" " * max(1, width - 18)) + "0" + (" " * max(1, width - 18)) + "+1.0")
        lines.append("Legend: ' ' 0.0, '·' <=0.2, '○' <=0.4, '●' <=0.6, '◉' <=0.8, '★' >0.8")

        return "\n".join(lines)

    def _field_to_display_cells(self, field, width, height):
        """Map grid amplitudes onto display cells with max pooling.

        Design decision: the visualization may be smaller than the semantic
        grid. Sampling one nearest grid point per character can miss a narrow
        one-point field spike. Max pooling from grid points into display cells
        guarantees that visible signals survive downsampling.
        """
        display_field = [
            [0.0 for _ in range(width)]
            for _ in range(height)
        ]

        for grid_index, amplitude in enumerate(field):
            if amplitude <= 0.0:
                continue

            x, y = self.coordinates[grid_index]

            if math.sqrt((x * x) + (y * y)) > 1.0:
                continue

            column = int(round(((x + 1.0) / 2.0) * (width - 1)))
            row = int(round(((1.0 - y) / 2.0) * (height - 1)))

            if amplitude > display_field[row][column]:
                display_field[row][column] = amplitude

        return display_field

    def _border_tolerance(self, width, height):
        """Choose a border thickness that remains visible at small sizes."""
        return 1.25 / min(width, height)

    def _nearest_grid_index(self, coordinate):
        """Return the flat index of the nearest canonical coordinate."""
        best_index = 0
        best_distance = None

        for grid_index, grid_coordinate in enumerate(self.coordinates):
            distance = self.euclidean_distance(coordinate, grid_coordinate)

            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index = grid_index

        return best_index

    def _amplitude_to_character(self, amplitude):
        """Map a field amplitude to a display character."""
        if amplitude <= 0.0:
            return " "

        if amplitude <= 0.2:
            return "·"

        if amplitude <= 0.4:
            return "○"

        if amplitude <= 0.6:
            return "●"

        if amplitude <= 0.8:
            return "◉"

        return "★"


def run_tests():
    """Run the requested file-local tests and demonstrations."""
    print("a. Create SemanticSpace(resolution=30)")
    space = SemanticSpace(resolution=30)
    print(f"Total grid points: {space.total_points} (should be 900)")
    print()

    print("b. Hyperbolic distance grows faster near the boundary")
    center = (0.0, 0.0)
    middle = (0.5, 0.0)
    boundary_side = (0.9, 0.0)

    center_to_middle = space.poincare_distance(center, middle)
    center_to_boundary = space.poincare_distance(center, boundary_side)
    middle_to_boundary = space.poincare_distance(middle, boundary_side)
    middle_to_boundary_euclidean = space.euclidean_distance(middle, boundary_side)

    print(f"Poincare (0.0, 0.0) -> (0.5, 0.0): {center_to_middle:.3f} (about 1.099)")
    print(f"Poincare (0.0, 0.0) -> (0.9, 0.0): {center_to_boundary:.3f} (about 2.944)")
    print(f"Poincare (0.5, 0.0) -> (0.9, 0.0): {middle_to_boundary:.3f}")
    print(f"Euclidean (0.5, 0.0) -> (0.9, 0.0): {middle_to_boundary_euclidean:.3f}")
    print("The Euclidean step is only 0.4, but hyperbolic distance is much larger near norm 1.")
    print()

    print("c. Project 5 random 64-dim vectors onto the grid")
    generator = random.Random(7)

    for vector_number in range(1, 6):
        embedding = [generator.uniform(-1.0, 1.0) for _ in range(64)]
        projected_coordinate = space._embedding_to_coordinate(embedding)
        grid_index = space.project_to_grid(embedding)
        nearest_coordinate = space.get_coordinate(grid_index)

        print(
            f"Vector {vector_number}: projected "
            f"({projected_coordinate[0]: .3f}, {projected_coordinate[1]: .3f}) "
            f"-> grid index {grid_index}, nearest grid coordinate "
            f"({nearest_coordinate[0]: .3f}, {nearest_coordinate[1]: .3f})"
        )

    print()

    print("d. Empty space ASCII visualization")
    print(space.visualize(width=40, height=20))
    print()

    print("e. Fake field with one high-amplitude point")
    field = [0.0 for _ in range(space.total_points)]
    highlighted_index = space._nearest_grid_index((0.25, -0.25))
    field[highlighted_index] = 1.0

    print(f"Highlighted grid index: {highlighted_index}")
    print(space.visualize(field=field, width=40, height=20))


if __name__ == "__main__":
    run_tests()
