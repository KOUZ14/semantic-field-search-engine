import io
import math
import os
import unittest
from contextlib import redirect_stdout

from engine.visualizer import FieldVisualizer


class FakeSpace:
    def __init__(self, resolution=21):
        self.resolution = resolution
        self.coordinates = []
        for row in range(resolution):
            for column in range(resolution):
                x = (column / (resolution - 1)) * 2.0 - 1.0
                y = 1.0 - ((row / (resolution - 1)) * 2.0)
                self.coordinates.append((x, y))
        self.total_points = len(self.coordinates)

    def get_coordinate(self, grid_index):
        return self.coordinates[grid_index]

    def nearest_index(self, coordinate):
        best_index = 0
        best_distance = None
        for index, candidate in enumerate(self.coordinates):
            distance = math.sqrt(
                ((candidate[0] - coordinate[0]) * (candidate[0] - coordinate[0]))
                + ((candidate[1] - coordinate[1]) * (candidate[1] - coordinate[1]))
            )
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index = index
        return best_index

    def _nearest_grid_index(self, coordinate):
        return self.nearest_index(coordinate)


class FakePotential:
    def __init__(self, space):
        self.space = space
        self.well_words = ["running_shoe", "footwear", "warm", "jacket"]
        self.well_coordinates = [(-0.2, 0.3), (-0.1, 0.4), (0.3, -0.1), (0.4, -0.2)]
        self.wells = [
            (space.nearest_index(coordinate), 1.0, 0.1)
            for coordinate in self.well_coordinates
        ]

    def nearest_concept(self, grid_index, top_k=1):
        origin = self.space.get_coordinate(grid_index)
        distances = []
        for word, coordinate in zip(self.well_words, self.well_coordinates):
            distance = math.sqrt(
                ((origin[0] - coordinate[0]) * (origin[0] - coordinate[0]))
                + ((origin[1] - coordinate[1]) * (origin[1] - coordinate[1]))
            )
            distances.append((word, distance))
        distances.sort(key=lambda item: item[1])
        return distances[:top_k]


class FieldVisualizerStaticTest(unittest.TestCase):
    def setUp(self):
        os.environ["SEMANTIC_VISUALIZER_NO_CURSES"] = "1"
        self.space = FakeSpace()
        self.potential = FakePotential(self.space)
        self.visualizer = FieldVisualizer(self.space, self.potential)

    def tearDown(self):
        self.visualizer.close()

    def render(self, field, phase, psi, peaks):
        capture = io.StringIO()
        with redirect_stdout(capture):
            returned = self.visualizer.render_static(field, phase, psi, peaks)
        self.assertEqual(capture.getvalue().strip(), returned.strip())
        return returned

    def test_empty_field_shows_blank_disk_without_peaks(self):
        field = [0.0 for _ in range(self.space.total_points)]

        drawing = self.render(field, "gas", 0.0, [])

        self.assertIn("[GAS]", drawing)
        self.assertIn("·", drawing)
        self.assertIn("(none)", drawing)
        self.assertNotIn("running_shoe", drawing)

    def test_palette_matches_requested_thresholds(self):
        character_for = self.visualizer._amplitude_to_character

        self.assertEqual(character_for(-0.1), "▼")
        self.assertEqual(character_for(0.0), " ")
        self.assertEqual(character_for(0.01), "·")
        self.assertEqual(character_for(0.15), "∘")
        self.assertEqual(character_for(0.3), "○")
        self.assertEqual(character_for(0.5), "●")
        self.assertEqual(character_for(0.7), "◉")
        self.assertEqual(character_for(0.9), "★")

    def test_single_center_peak_renders_star(self):
        field = [0.0 for _ in range(self.space.total_points)]
        center_index = self.space.nearest_index((0.0, 0.0))
        field[center_index] = 1.0
        peaks = [{
            "grid_index": center_index,
            "coordinate": self.space.get_coordinate(center_index),
            "amplitude": 1.0,
            "nearest_concepts": [("running_shoe", 0.0)],
        }]

        drawing = self.render(field, "crystal", 0.95, peaks)

        self.assertIn("★", drawing)
        self.assertIn("[CRYSTAL]", drawing)

    def test_running_shoe_crystal_labels_peak(self):
        field = [0.0 for _ in range(self.space.total_points)]
        peak_index = self.space.nearest_index((-0.2, 0.3))
        field[peak_index] = 0.94
        peaks = [{
            "grid_index": peak_index,
            "coordinate": self.space.get_coordinate(peak_index),
            "amplitude": 0.94,
            "nearest_concepts": [("running_shoe", 0.0)],
        }]

        drawing = self.render(field, "crystal", 0.84, peaks)

        self.assertIn("running_shoe", drawing)
        self.assertIn("★ running_shoe (0.94)", drawing)

    def test_warm_query_can_render_diffuse_gas_peaks(self):
        field = [0.0 for _ in range(self.space.total_points)]
        warm_index = self.space.nearest_index((0.3, -0.1))
        jacket_index = self.space.nearest_index((0.4, -0.2))
        field[warm_index] = 0.42
        field[jacket_index] = 0.35
        peaks = [
            {
                "grid_index": warm_index,
                "coordinate": self.space.get_coordinate(warm_index),
                "amplitude": 0.42,
                "nearest_concepts": [("warm", 0.0)],
            },
            {
                "grid_index": jacket_index,
                "coordinate": self.space.get_coordinate(jacket_index),
                "amplitude": 0.35,
                "nearest_concepts": [("jacket", 0.0)],
            },
        ]

        drawing = self.render(field, "gas", 0.18, peaks)

        self.assertIn("[GAS]", drawing)
        self.assertIn("○ warm (0.42)", drawing)
        self.assertIn("○ jacket (0.35)", drawing)


if __name__ == "__main__":
    unittest.main()
