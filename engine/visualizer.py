"""Terminal visualizer for semantic field evolution.

The curses path is for watching the field move in real time. The static path is
plain stdout and is intentionally deterministic so tests can exercise it without
terminal control codes.
"""

import atexit
import inspect
import math
import os
import sys
import time


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class FieldVisualizer:
    """Render semantic field amplitudes in a terminal."""

    FIELD_WIDTH = 40
    FIELD_HEIGHT = 20

    def __init__(self, space, potential):
        """Store layout references and initialize curses when possible."""
        self.space = space
        self.potential = potential
        self.screen = None
        self._curses = None
        self._curses_active = False

        self._initialize_curses()
        atexit.register(self.close)

    def render(self, field, iteration, phase, psi, query, peaks):
        """Render one animation frame in curses, falling back to stdout."""
        lines = self._build_frame_lines(
            field,
            phase=phase,
            psi=psi,
            peaks=peaks,
            query=query,
            iteration=iteration,
            include_vocabulary=True,
        )

        if self.screen is None:
            print("\n".join(lines))
            return "\n".join(lines)

        self.screen.erase()
        max_y, max_x = self.screen.getmaxyx()

        for row, line in enumerate(lines[:max_y]):
            try:
                self.screen.addstr(row, 0, line[:max(0, max_x - 1)])
            except Exception:
                pass

        self.screen.refresh()
        return "\n".join(lines)

    def animate(self, solver, initial_field, D, phase, query):
        """Step the solver and render frames until convergence."""
        field = list(initial_field)
        delta_t, epsilon, max_iterations = self._phase_params(solver, phase)

        if hasattr(solver, "check_stability"):
            stable, recommended_delta_t = solver.check_stability(D, delta_t)
            if not stable:
                delta_t = recommended_delta_t

        converged = False
        iteration = 0

        try:
            for iteration in range(1, max_iterations + 1):
                previous = list(field)
                step_result = self._call_solver_step(solver, field, D, delta_t)
                field, step_converged = self._parse_step_result(step_result)

                if step_converged is None:
                    step_converged = self._max_delta(previous, field) < epsilon

                converged = bool(step_converged)
                psi = self._compute_psi(field)
                peaks = self._find_peaks(field, min_amplitude=0.3)
                self.render(field, iteration, phase, psi, query, peaks)

                if converged:
                    break

                time.sleep(0.05)
        finally:
            self.close()

        return {
            "field": field,
            "iterations": iteration,
            "converged": converged,
        }

    def render_static(self, field, phase, psi, peaks):
        """Print a non-curses visualization and return it as a string."""
        lines = self._build_frame_lines(
            field,
            phase=phase,
            psi=psi,
            peaks=peaks,
            query=None,
            iteration=None,
            include_vocabulary=False,
        )
        drawing = "\n".join(lines)
        print(drawing)
        return drawing

    def close(self):
        """Restore terminal state after curses rendering."""
        if not self._curses_active or self._curses is None:
            return

        try:
            self._curses.nocbreak()
        except Exception:
            pass

        try:
            if self.screen is not None:
                self.screen.keypad(False)
        except Exception:
            pass

        try:
            self._curses.echo()
        except Exception:
            pass

        try:
            self._curses.curs_set(1)
        except Exception:
            pass

        try:
            self._curses.endwin()
        except Exception:
            pass

        self.screen = None
        self._curses_active = False

    def _initialize_curses(self):
        if os.environ.get("SEMANTIC_VISUALIZER_NO_CURSES") == "1":
            return

        if not sys.stdin.isatty() or not sys.stdout.isatty():
            return

        term = os.environ.get("TERM", "")
        if term in ("", "dumb"):
            return

        try:
            import curses

            self._curses = curses
            self.screen = curses.initscr()
            curses.noecho()
            curses.cbreak()
            self.screen.keypad(True)
            self.screen.nodelay(True)
            try:
                curses.curs_set(0)
            except Exception:
                pass
            self._curses_active = True
        except Exception:
            self.screen = None
            self._curses = None
            self._curses_active = False

    def _build_frame_lines(
        self,
        field,
        phase,
        psi,
        peaks,
        query,
        iteration,
        include_vocabulary,
    ):
        self._validate_field(field)

        phase_tag = self._phase_tag(phase)
        peak_records = self._normalize_peaks(peaks)
        grid = self._field_to_display_grid(field, self.FIELD_WIDTH, self.FIELD_HEIGHT)
        self._draw_disk_boundary(grid)

        if include_vocabulary:
            self._overlay_vocabulary(grid)

        self._overlay_peaks(grid, peak_records)

        inner_width = max(70, self.FIELD_WIDTH + 4)
        lines = []
        lines.append("┌" + ("─" * inner_width) + "┐")
        lines.append("│" + self._pad_line("SEMANTIC FIELD SEARCH", inner_width, right=phase_tag) + "│")

        if query is not None:
            lines.append("│" + self._pad_line('Query: "{query}"'.format(query=query), inner_width) + "│")

        status = "Phase: {phase} Ψ={psi:.3f}".format(phase=phase_tag, psi=float(psi))
        if iteration is not None:
            status += " iter={iteration}".format(iteration=iteration)
        lines.append("│" + self._pad_line(status, inner_width) + "│")
        lines.append("├" + ("─" * inner_width) + "┤")

        for row in grid:
            lines.append("│" + self._pad_line("  " + "".join(row), inner_width) + "│")

        lines.append("├" + ("─" * inner_width) + "┤")
        lines.append("│" + self._pad_line("Top peaks:", inner_width) + "│")

        peak_lines = self._format_peak_lines(peak_records)
        if not peak_lines:
            peak_lines = ["(none)"]

        for line in peak_lines[:5]:
            lines.append("│" + self._pad_line(line, inner_width) + "│")

        lines.append("└" + ("─" * inner_width) + "┘")
        return lines

    def _field_to_display_grid(self, field, width, height):
        cells = [
            [0.0 for _ in range(width)]
            for _ in range(height)
        ]

        for grid_index, amplitude in enumerate(field):
            x, y = self.space.get_coordinate(grid_index)
            if math.sqrt((x * x) + (y * y)) > 1.0:
                continue

            row, column = self._coordinate_to_cell((x, y), width, height)
            if abs(amplitude) > abs(cells[row][column]):
                cells[row][column] = amplitude

        return [
            [self._amplitude_to_character(value) for value in row]
            for row in cells
        ]

    def _draw_disk_boundary(self, grid):
        height = len(grid)
        width = len(grid[0]) if height else 0
        tolerance = self._border_tolerance(width, height)

        for row in range(height):
            y = 1.0 - ((row / (height - 1)) * 2.0)
            for column in range(width):
                x = (column / (width - 1)) * 2.0 - 1.0
                radius = math.sqrt((x * x) + (y * y))
                if abs(radius - 1.0) <= tolerance:
                    grid[row][column] = "·"
                elif radius > 1.0:
                    grid[row][column] = " "

    def _overlay_vocabulary(self, grid):
        self._ensure_wells()

        words = getattr(self.potential, "well_words", [])
        coordinates = getattr(self.potential, "well_coordinates", [])
        wells = getattr(self.potential, "wells", [])

        for index, word in enumerate(words):
            if index < len(coordinates):
                coordinate = coordinates[index]
            elif index < len(wells):
                coordinate = self.space.get_coordinate(wells[index][0])
            else:
                continue

            row, column = self._coordinate_to_cell(
                coordinate,
                self.FIELD_WIDTH,
                self.FIELD_HEIGHT,
            )
            self._write_label(grid, row, column, self._short_concept_label(word))

    def _overlay_peaks(self, grid, peaks):
        for peak in peaks:
            coordinate = peak.get("coordinate")
            if coordinate is None and peak.get("grid_index") is not None:
                coordinate = self.space.get_coordinate(peak["grid_index"])
            if coordinate is None:
                continue

            row, column = self._coordinate_to_cell(
                coordinate,
                self.FIELD_WIDTH,
                self.FIELD_HEIGHT,
            )
            grid[row][column] = "★"
            label = peak.get("label") or self._nearest_label(peak)
            if label:
                self._write_peak_label(grid, row, column, label)

    def _write_peak_label(self, grid, row, column, label):
        text = " " + label[:12]
        width = len(grid[0])
        start = column + 1
        if start + len(text) > width:
            start = max(0, column - len(text))
        self._write_label(grid, row, start, text)
        grid[row][column] = "★"

    def _write_label(self, grid, row, column, label):
        if row < 0 or row >= len(grid):
            return

        width = len(grid[row])
        for offset, character in enumerate(label):
            target = column + offset
            if 0 <= target < width:
                grid[row][target] = character

    def _normalize_peaks(self, peaks):
        if not peaks:
            return []

        records = []

        for peak in peaks:
            record = self._normalize_peak(peak)
            if record is not None:
                records.append(record)

        records.sort(key=lambda item: item.get("amplitude", 0.0), reverse=True)
        return records

    def _normalize_peak(self, peak):
        if isinstance(peak, dict):
            grid_index = peak.get("grid_index")
            coordinate = peak.get("coordinate")
            amplitude = float(peak.get("amplitude", 0.0))
            label = peak.get("label") or peak.get("word") or peak.get("concept")

            nearest = peak.get("nearest_concepts") or []
            if label is None and nearest:
                first = nearest[0]
                label = first[0] if isinstance(first, (tuple, list)) else str(first)

            if coordinate is None and grid_index is not None:
                coordinate = self.space.get_coordinate(grid_index)
            if grid_index is None and coordinate is not None:
                grid_index = self._nearest_grid_index(coordinate)

            return {
                "grid_index": grid_index,
                "coordinate": coordinate,
                "amplitude": amplitude,
                "label": label,
            }

        if isinstance(peak, (tuple, list)):
            if len(peak) >= 3 and isinstance(peak[0], str):
                coordinate = peak[2]
                grid_index = self._nearest_grid_index(coordinate)
                return {
                    "grid_index": grid_index,
                    "coordinate": coordinate,
                    "amplitude": float(peak[1]),
                    "label": peak[0],
                }
            if len(peak) >= 2 and isinstance(peak[0], int):
                grid_index = peak[0]
                return {
                    "grid_index": grid_index,
                    "coordinate": self.space.get_coordinate(grid_index),
                    "amplitude": float(peak[1]),
                    "label": None,
                }
            if len(peak) >= 2 and isinstance(peak[0], (tuple, list)):
                coordinate = tuple(peak[0])
                grid_index = self._nearest_grid_index(coordinate)
                return {
                    "grid_index": grid_index,
                    "coordinate": coordinate,
                    "amplitude": float(peak[1]),
                    "label": None,
                }

        return None

    def _format_peak_lines(self, peaks):
        lines = []

        for peak in peaks:
            amplitude = peak.get("amplitude", 0.0)
            coordinate = peak.get("coordinate")
            if coordinate is None and peak.get("grid_index") is not None:
                coordinate = self.space.get_coordinate(peak["grid_index"])
            if coordinate is None:
                coordinate = (0.0, 0.0)

            label = peak.get("label") or self._nearest_label(peak) or "unknown"
            symbol = self._amplitude_to_character(amplitude)
            if amplitude >= 0.9:
                symbol = "★"

            lines.append(
                "{symbol} {label} ({amplitude:.2f}) at ({x:.1f},{y:.1f})".format(
                    symbol=symbol,
                    label=label,
                    amplitude=amplitude,
                    x=coordinate[0],
                    y=coordinate[1],
                )
            )

        return lines

    def _nearest_label(self, peak):
        grid_index = peak.get("grid_index")
        if grid_index is None:
            coordinate = peak.get("coordinate")
            if coordinate is None:
                return None
            grid_index = self._nearest_grid_index(coordinate)

        if not hasattr(self.potential, "nearest_concept"):
            return None

        nearest = self.potential.nearest_concept(grid_index, top_k=1)
        if not nearest:
            return None

        first = nearest[0]
        return first[0] if isinstance(first, (tuple, list)) else str(first)

    def _find_peaks(self, field, min_amplitude=0.3):
        peaks = []
        resolution = self.space.resolution

        for index, amplitude in enumerate(field):
            if amplitude <= min_amplitude:
                continue

            row = index // resolution
            column = index % resolution
            neighbors = []
            if row > 0:
                neighbors.append(index - resolution)
            if row < resolution - 1:
                neighbors.append(index + resolution)
            if column > 0:
                neighbors.append(index - 1)
            if column < resolution - 1:
                neighbors.append(index + 1)

            if all(amplitude > field[neighbor] for neighbor in neighbors):
                coordinate = self.space.get_coordinate(index)
                peaks.append({
                    "grid_index": index,
                    "coordinate": coordinate,
                    "amplitude": amplitude,
                    "label": self._nearest_label({"grid_index": index}),
                })

        peaks.sort(key=lambda peak: peak["amplitude"], reverse=True)
        return peaks

    def _compute_psi(self, field):
        masses = [max(value, 0.0) for value in field]
        total_mass = sum(masses)

        if total_mass <= 0.0:
            return 0.0
        if len(masses) <= 1:
            return 1.0

        entropy = 0.0
        for mass in masses:
            if mass <= 0.0:
                continue
            probability = mass / total_mass
            entropy -= probability * math.log(probability + 1e-12)

        psi = 1.0 - (entropy / math.log(len(masses)))
        return max(0.0, min(1.0, psi))

    def _phase_params(self, solver, phase):
        if hasattr(solver, "get_phase_params"):
            return solver.get_phase_params(str(phase).lower())
        return 0.1, 1e-4, 500

    def _call_solver_step(self, solver, field, D, delta_t):
        signature = inspect.signature(solver.step)
        parameter_count = len(signature.parameters)

        if parameter_count >= 3:
            return solver.step(field, D, delta_t)
        if parameter_count == 2:
            return solver.step(field, D)
        return solver.step()

    def _parse_step_result(self, result):
        if isinstance(result, dict):
            field = result.get("field") or result.get("new_field")
            converged = result.get("converged")
            if field is None:
                raise ValueError("solver step result dictionary must include field")
            return list(field), converged

        if isinstance(result, tuple):
            if len(result) >= 2 and isinstance(result[1], bool):
                return list(result[0]), result[1]
            if len(result) >= 2 and isinstance(result[1], dict):
                return list(result[0]), result[1].get("converged")
            if result:
                return list(result[0]), None

        return list(result), None

    def _max_delta(self, previous, current):
        if not previous:
            return 0.0
        return max(abs(left - right) for left, right in zip(previous, current))

    def _coordinate_to_cell(self, coordinate, width, height):
        x, y = coordinate
        column = int(round(((x + 1.0) / 2.0) * (width - 1)))
        row = int(round(((1.0 - y) / 2.0) * (height - 1)))
        row = max(0, min(height - 1, row))
        column = max(0, min(width - 1, column))
        return row, column

    def _nearest_grid_index(self, coordinate):
        if hasattr(self.space, "_nearest_grid_index"):
            return self.space._nearest_grid_index(coordinate)

        best_index = 0
        best_distance = None
        for index in range(self.space.total_points):
            candidate = self.space.get_coordinate(index)
            distance = math.sqrt(
                ((candidate[0] - coordinate[0]) * (candidate[0] - coordinate[0]))
                + ((candidate[1] - coordinate[1]) * (candidate[1] - coordinate[1]))
            )
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index = index
        return best_index

    def _ensure_wells(self):
        if getattr(self.potential, "wells", None):
            return
        if hasattr(self.potential, "build_wells"):
            self.potential.build_wells()

    def _short_concept_label(self, word):
        return str(word).replace(" ", "_")[:3]

    def _amplitude_to_character(self, amplitude):
        if amplitude < 0.0:
            return "▼"
        if amplitude == 0.0:
            return " "
        if amplitude < 0.15:
            return "·"
        if amplitude < 0.3:
            return "∘"
        if amplitude < 0.5:
            return "○"
        if amplitude < 0.7:
            return "●"
        if amplitude < 0.9:
            return "◉"
        return "★"

    def _border_tolerance(self, width, height):
        return 1.25 / min(width, height)

    def _phase_tag(self, phase):
        normalized = str(phase).strip().upper()
        if normalized not in ("GAS", "LIQUID", "CRYSTAL"):
            normalized = "GAS"
        return "[{phase}]".format(phase=normalized)

    def _pad_line(self, left, width, right=None):
        left = str(left)
        if right is None:
            return left[:width].ljust(width)

        right = str(right)
        available_left = max(0, width - len(right) - 1)
        left = left[:available_left]
        gap = width - len(left) - len(right)
        return left + (" " * max(1, gap)) + right

    def _validate_field(self, field):
        if len(field) != self.space.total_points:
            raise ValueError("field must contain one value per grid point")


def _load_vocabulary():
    import json

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(project_root, "data", "vocabulary.json")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _gaussian_field(space, center, sigma, amplitude=1.0):
    field = []
    sigma_squared = sigma * sigma

    for point in space.coordinates:
        dx = point[0] - center[0]
        dy = point[1] - center[1]
        distance_squared = (dx * dx) + (dy * dy)
        field.append(amplitude * math.exp(-distance_squared / (2.0 * sigma_squared)))

    return field


def _print_static_case(title, visualizer, field, phase, psi, peaks):
    print(title)
    visualizer.render_static(field, phase, psi, peaks)
    print()


def run_tests():
    """Run static visualizer demonstrations."""
    os.environ["SEMANTIC_VISUALIZER_NO_CURSES"] = "1"

    from engine.injector import QueryInjector
    from engine.potential import SemanticPotential
    from engine.readout import FieldReadout
    from engine.solver import FieldSolver
    from engine.space import SemanticSpace
    from model.trainer import Trainer

    vocabulary = _load_vocabulary()
    space = SemanticSpace(resolution=51)
    potential = SemanticPotential(space, vocabulary)
    potential.compute_landscape()
    solver = FieldSolver(space, potential, lambda_coupling=2.0)
    readout = FieldReadout(space, potential)
    visualizer = FieldVisualizer(space, potential)

    empty = [0.0 for _ in range(space.total_points)]
    _print_static_case("a. Empty field", visualizer, empty, "gas", 0.0, [])

    center = _gaussian_field(space, (0.0, 0.0), sigma=0.06, amplitude=1.0)
    center_index = space._nearest_grid_index((0.0, 0.0))
    center_peaks = [{
        "grid_index": center_index,
        "coordinate": space.get_coordinate(center_index),
        "amplitude": max(center),
        "nearest_concepts": potential.nearest_concept(center_index, top_k=1),
    }]
    _print_static_case("b. Single peak at center", visualizer, center, "crystal", 1.0, center_peaks)

    trainer = Trainer(epochs=0)
    trainer.load_existing_best_weights()
    injector = QueryInjector(space, vocabulary, trainer)

    running = injector.inject("best running shoe under $80")
    delta_t, epsilon, max_iterations = solver.get_phase_params(running["phase"])
    running_result = solver.solve(
        running["initial_field"],
        running["diffusion"],
        max_iterations=max_iterations,
        epsilon=epsilon,
        delta_t=delta_t,
    )
    running_field = running_result["field"]
    running_peaks = readout.find_peaks(running_field)
    running_psi = readout.compute_psi(running_field)
    running_phase = readout.classify_result_phase(running_psi)
    _print_static_case(
        'c. Settled field from "best running shoe under $80"',
        visualizer,
        running_field,
        running_phase,
        running_psi,
        running_peaks,
    )

    warm = injector.inject("something warm")
    delta_t, epsilon, max_iterations = solver.get_phase_params("gas")
    warm_result = solver.solve(
        warm["initial_field"],
        warm["diffusion"],
        max_iterations=max_iterations,
        epsilon=epsilon,
        delta_t=delta_t,
    )
    warm_field = warm_result["field"]
    warm_peaks = readout.find_peaks(warm_field, min_amplitude=0.2)
    warm_psi = readout.compute_psi(warm_field)
    _print_static_case(
        'd. Settled field from "something warm"',
        visualizer,
        warm_field,
        "gas",
        warm_psi,
        warm_peaks,
    )


if __name__ == "__main__":
    run_tests()
